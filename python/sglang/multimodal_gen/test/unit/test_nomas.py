# SPDX-License-Identifier: Apache-2.0
"""Weightless Nomas tests: DiT segment session, pipeline stages and request contracts."""

import json
from contextlib import nullcontext
from dataclasses import fields
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from sglang.multimodal_gen.configs.models.dits.nomas import NomasArchConfig, NomasConfig
from sglang.multimodal_gen.configs.models.vaes.nomas import (
    NomasVAEArchConfig,
    NomasVAEConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.nomas import (
    NomasPipelineConfig,
    nomas_postprocess_text,
)
from sglang.multimodal_gen.runtime.layers import nomas_ops
from sglang.multimodal_gen.runtime.layers.kvcache.nomas_segment_cache import (
    NomasAttentionPlan,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import (
    Fp8Config,
    _quantize_block_fp8_activation,
)
from sglang.multimodal_gen.runtime.loader.checkpoints.nomas import (
    FP8_CHECKPOINT_FORMAT,
    Fp8Linear,
    NomasInt8Config,
    QuantoInt8Linear,
    configure_nomas_int8,
    inspect_nomas_fp8_checkpoint,
    inspect_nomas_int8_checkpoint,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.transformer_loader import (
    TransformerLoader,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.vae_loader import VAELoader
from sglang.multimodal_gen.runtime.loader.transformer_load_utils import (
    resolve_transformer_quant_load_spec,
)
from sglang.multimodal_gen.runtime.models.dits.nomas import (
    NomasTransformer3DModel,
    _add_camera_residual,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from sglang.multimodal_gen.runtime.models.vaes.nomas import (
    GenExpertArch,
    NomasPixelUMMDecoder,
    window_starts,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.nomas.denoise_loop import (
    NomasLatentSession,
    NomasSegmentCondition,
)
from sglang.multimodal_gen.runtime.platforms import current_platform

# The framework's parallel linears resolve the TP group at construction.
pytestmark = pytest.mark.usefixtures("single_process_model_parallel")

# On ROCm, Inductor's fused kernels are not bitwise equal to eager, and the
# dynamic-shape create_block_mask compile fails, so these checks are CUDA-only.
is_nvidia_cuda = torch.cuda.is_available() and current_platform.is_cuda()


def tiny_model(device="cpu", backend="sdpa"):
    torch.manual_seed(123)
    model = (
        NomasTransformer3DModel(
            NomasConfig(
                arch_config=NomasArchConfig(
                    hidden_size=256,
                    num_attention_heads=2,
                    num_layers=2,
                )
            ),
            attention_backend=backend,
        )
        .eval()
        .requires_grad_(False)
    )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 1 and "norm" in name and name.endswith("weight"):
                p.fill_(1)
            else:
                p.normal_(0, 0.02)
    return model.to(device)


@torch.inference_mode()
def test_int8_checkpoint_roundtrip_matches_dequantized_dit(tmp_path):
    """Official key aliases and mixed-dtype loading must retain full DiT output."""
    from sglang.multimodal_gen.runtime.loader.fsdp_load import maybe_load_fsdp_model
    from sglang.multimodal_gen.runtime.loader.weight_load_plan import WeightLoadPlan

    reference = tiny_model().bfloat16()
    state = reference.state_dict()
    targets = (
        "time_in.mlp.0",
        "txt_in.input_embedder",
        "double_blocks.0.img_attn_q",
        "double_blocks.0.img_mlp.fc_in",
        "double_blocks.0.img_mlp.fc_out",
        "double_blocks.0.img_mod.linear",
    )
    manifest = {}
    generator = torch.Generator().manual_seed(789)
    for name in targets:
        weight = state.pop(name + ".weight")
        out_features, in_features = weight.shape
        scales = (
            torch.rand(out_features, in_features // 128, generator=generator) * 0.001
            + 0.0001
        )
        quantized = torch.randint(
            -127, 128, weight.shape, generator=generator, dtype=torch.int8
        )
        dequantized = (
            (quantized.float().reshape(out_features, -1, 128) * scales[..., None])
            .reshape_as(weight)
            .bfloat16()
        )
        dict(reference.named_parameters())[name + ".weight"].copy_(dequantized)
        source_name = name.replace(".fc_in", ".fc1").replace(".fc_out", ".fc2")
        state[source_name + ".weight_q"] = quantized
        state[source_name + ".weight_scale"] = scales
        manifest[source_name] = list(weight.shape)
    path = tmp_path / "nomas-int8.safetensors"
    save_file(
        state,
        path,
        metadata={
            "format": "nomas-int8-bf16-single-v1",
            "group_size": "128",
            "quantization": "symmetric_int8_absmax",
            "compute_dtype": "bfloat16",
            "rounding": "half_away_from_zero",
            "model_type": "HY-Nomas-G/2-32324-MMDiT",
            "layers": json.dumps(manifest),
        },
    )
    quant = NomasTransformer3DModel.resolve_checkpoint_quantization([path])
    with pytest.raises(ValueError, match="one complete safetensors file"):
        NomasTransformer3DModel.resolve_checkpoint_quantization([path, path])
    spec = resolve_transformer_quant_load_spec(
        hf_config={},
        server_args=SimpleNamespace(quantization=None, nunchaku_config=None),
        safetensors_list=[str(path)],
        component_model_path=str(tmp_path),
        model_cls=NomasTransformer3DModel,
        cls_name="NomasTransformer3DModel",
        checkpoint_quant_config=quant,
    )
    quant = spec.quant_config
    assert isinstance(quant, NomasInt8Config)
    assert set(quant.layer_shapes) == set(targets)
    loaded = maybe_load_fsdp_model(
        NomasTransformer3DModel,
        {
            "config": NomasConfig(arch_config=reference.config),
            "quant_config": quant,
            "attention_backend": "sdpa",
        },
        [str(path)],
        torch.device("cpu"),
        1,
        1,
        None,
        torch.float32,
        component_starts_on_cpu=True,
        pin_cpu_memory=False,
        strict=True,
        weight_load_plan=WeightLoadPlan(checkpoint_load_device=torch.device("cpu")),
    )
    scales_before = {
        name: module.weight_scale.clone()
        for name, module in loaded.named_modules()
        if hasattr(module, "weight_scale")
    }
    # The loader sets mixed parameter dtypes; residency only moves devices.
    loaded.to("cpu")
    for name, scales in scales_before.items():
        layer = loaded.get_submodule(name)
        assert layer.weight.dtype == torch.int8
        assert layer.weight_scale.dtype == torch.float32
        assert torch.equal(layer.weight_scale, scales)
    latent = torch.randn(1, 32, 2, 2, 2, generator=generator).bfloat16()
    cond = condition(dtype=torch.bfloat16)
    timestep = torch.tensor([0.5], dtype=torch.bfloat16)

    def predict(model):
        return model(
            latent,
            cond.text_states,
            timestep,
            text_mask=cond.text_mask,
            cache=model.allocate_cache(32),
        )

    torch.testing.assert_close(predict(loaded), predict(reference), rtol=0, atol=0)


def test_int8_transformer_loader_rejects_fsdp(tmp_path):
    """Checkpoint detection must reject FSDP before allocating a Nomas DiT."""
    path = tmp_path / "nomas-int8.safetensors"
    save_file(
        {
            "double_blocks.0.img_mlp.fc1.weight_q": torch.zeros(
                2, 128, dtype=torch.int8
            ),
            "double_blocks.0.img_mlp.fc1.weight_scale": torch.ones(2, 1),
        },
        path,
        metadata={
            "format": "nomas-int8-bf16-single-v1",
            "group_size": "128",
            "quantization": "symmetric_int8_absmax",
            "compute_dtype": "bfloat16",
            "rounding": "half_away_from_zero",
            "model_type": "HY-Nomas-G/2-32324-MMDiT",
            "layers": json.dumps({"double_blocks.0.img_mlp.fc1": [2, 128]}),
        },
    )
    (tmp_path / "config.json").write_text(
        json.dumps({"_class_name": "NomasTransformer3DModel"})
    )
    args = SimpleNamespace(
        component_weights_paths={},
        component_quantizations={},
        component_quantization_ignored_layers={},
        transformer_weights_path=None,
        quantization=None,
        nunchaku_config=None,
        model_paths={},
        pipeline_config=SimpleNamespace(
            dit_config=NomasConfig(), transformer_class_override=None
        ),
        should_start_component_on_cpu=lambda _: True,
        should_use_fsdp_for_component=lambda _: True,
    )
    # Use real checkpoint discovery, model hook, resolver and capability check.
    # Model allocation is forbidden: the error must happen before loading weights.
    with (
        patch.object(
            NomasTransformer3DModel,
            "__init__",
            side_effect=AssertionError("FSDP must be rejected before model allocation"),
        ),
        pytest.raises(ValueError, match="nomas_int8 does not support FSDP"),
    ):
        TransformerLoader().load_customized(str(tmp_path), args, "transformer")


def condition(device="cpu", dtype=torch.float32, padded=True):
    gen = torch.Generator().manual_seed(456)
    valid = 6 if padded else 8
    return NomasSegmentCondition(
        text_states=torch.randn(1, 8, 3584, generator=gen).to(
            device=device, dtype=dtype
        ),
        text_mask=(torch.arange(8, device=device)[None] < valid),
        camera_embedding=torch.randn(1, 2, 64, generator=gen).to(
            device=device, dtype=dtype
        ),
        camera_has_mask=torch.ones(1, device=device, dtype=torch.bool),
        text_offsets=(2, 4, valid),
        video_windows=((0, 1, 0), (1, 2, 1)),
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires CUDA graph capture",
)
@pytest.mark.parametrize("with_camera", [False, True])
@torch.inference_mode()
def test_offline_graph_replays_with_current_action_mask(with_camera):
    from functools import partial

    from msgspec.structs import replace

    model = tiny_model("cuda", "flex").bfloat16()
    runner = model.offline_graph(warmup=True)
    results = []
    shape = (2, 2, 2)
    padding = (True, False, True, True, True) if with_camera else (True, False, True)
    for index, padded in enumerate(padding):
        event = condition("cuda", torch.bfloat16, padded)
        if not with_camera:
            event = replace(event, camera_embedding=None, camera_has_mask=None)
        elif index == 2:
            event = replace(event, camera_embedding=-event.camera_embedding)
        elif index == 3:
            event = replace(
                event, camera_has_mask=torch.zeros_like(event.camera_has_mask)
            )

        def generate(graph_predict=None):
            session = NomasLatentSession(model, cache_capacity=0, seed=11, steps=2)
            return session.generate_segment(
                shape, event, cache_segment=False, graph_predict=graph_predict
            )

        expected = generate()
        result = generate(partial(runner.predict, warmup=index == 0))
        assert len(runner.entries) == 1
        assert torch.equal(result, expected)
        results.append(result)
    assert torch.equal(results[0], results[-1])
    for changed in results[1:-1]:
        assert not torch.equal(results[0], changed)
    model.release_cuda_graphs()
    assert not runner.entries and model.offline_graph(warmup=False) is None


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires CUDA",
)
@torch.inference_mode()
def test_offline_graph_uses_current_per_layer_history():
    from functools import partial

    from msgspec.structs import replace

    model = tiny_model("cuda", "flex").bfloat16()
    runner = model.offline_graph(warmup=True)
    shape = (2, 2, 2)
    second = replace(
        condition("cuda", torch.bfloat16, True),
        camera_embedding=None,
        camera_has_mask=None,
    )
    finals = []
    for i, padded in enumerate((True, False, True)):
        first = replace(
            condition("cuda", torch.bfloat16, padded),
            camera_embedding=None,
            camera_has_mask=None,
        )

        def generate(predict):
            session = NomasLatentSession(model, cache_capacity=16, seed=17, steps=2)
            if predict is not None:
                predict = partial(predict, cache=session.cache)
            first_latent = session.generate_segment(
                shape, first, cache_segment=True, graph_predict=predict
            )
            assert session.cache.valid_length == 16
            history = [
                {k: t.clone() for k, t in v.items()} for v in session.cache.layers
            ]
            second_latent = session.generate_segment(
                shape, second, cache_segment=False, graph_predict=predict
            )
            return first_latent, history, second_latent

        ref, reference_cache, last = generate(None)
        out, cache, actual = generate(partial(runner.predict, warmup=i == 0))
        assert torch.equal(ref, out) and torch.equal(last, actual)
        assert len(runner.entries) == 1
        for ref_layer, layer in zip(reference_cache, cache, strict=True):
            for name in ("k", "v"):
                assert torch.equal(ref_layer[name], layer[name])
        finals.append(actual)
    assert torch.equal(finals[0], finals[2]) and not torch.equal(finals[0], finals[1])
    model.release_cuda_graphs()
    assert not runner.entries and model.offline_graph(warmup=False) is None


def tiny_decoder():
    torch.manual_seed(5)
    arch = NomasVAEArchConfig(
        hidden_size=64,
        intermediate_size=128,
        num_layers=1,
        num_heads=2,
        num_kv_heads=1,
        head_dim=32,
    )
    return NomasPixelUMMDecoder(NomasVAEConfig(arch_config=arch)).eval()


@pytest.mark.parametrize("offload", [False, True])
def test_pixelumm_decode_under_offload_execution_context(offload):
    from sglang.multimodal_gen.runtime.pipelines_core.executors.pipeline_executor import (
        PipelineExecutor,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.nomas.stages import (
        NomasDecodingStage,
    )
    from sglang.multimodal_gen.runtime.server_args import set_global_server_args

    args = SimpleNamespace(
        pipeline_config=NomasPipelineConfig(vae_precision="fp32"),
        component_precisions={},
        disable_autocast=True,
        enable_torch_compile=False,
        use_fsdp_inference=False,
        should_cpu_offload_component=lambda name: offload and name == "vae",
    )
    set_global_server_args(args)
    decoder = tiny_decoder()
    stage = NomasDecodingStage(decoder)
    latent = torch.randn(1, 32, 2, 2, 2)
    raw = decoder.decode(latent).sample
    assert raw.is_inference()
    expected = (raw / 2 + 0.5).clamp(0, 1)
    with (
        patch(
            "sglang.multimodal_gen.runtime.pipelines_core.stages.decoding.get_local_torch_device",
            return_value=torch.device("cpu"),
        ),
        torch.inference_mode(),
        PipelineExecutor._stage_execution_context(stage, args),
    ):
        assert torch.is_inference_mode_enabled() is not offload
        pixels = stage.decode(latent, args, vae_dtype=torch.float32)
    torch.testing.assert_close(pixels, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA fusion")
@pytest.mark.parametrize("tokens", [1280, 26400])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_shared_modulation_and_residual_preserve_rounding(tokens, dtype):
    from sglang.multimodal_gen.runtime.models.dits.nomas_layers import (
        gated_residual,
        modulate,
    )

    gen = torch.Generator(device="cuda").manual_seed(831)
    x = torch.randn(1, tokens, 2048, device="cuda", dtype=dtype, generator=gen)
    update = torch.randn(x.shape, device="cuda", dtype=dtype, generator=gen)
    shift, scale, gate = torch.randn(
        1, 3 * 2048, device="cuda", dtype=torch.bfloat16, generator=gen
    ).chunk(3, -1)
    # BF16 exercises the fused path; FP32 covers camera-promoted residuals.
    expected = x * (1 + scale[:, None]) + shift[:, None]
    assert torch.equal(modulate(x, shift, scale), expected)
    expected = x + update * gate[:, None]
    assert torch.equal(gated_residual(x, update, gate), expected)
    # Non-contiguous sequence views must retain the same fallback semantics.
    assert torch.equal(
        gated_residual(x[:, ::2], update[:, ::2], gate), expected[:, ::2]
    )


@pytest.mark.skipif(not is_nvidia_cuda, reason="fused kernels need CUDA")
@torch.inference_mode()
def test_fused_qk_norm_rope_and_modulate_cast_are_bitwise_exact():
    from sglang.multimodal_gen.runtime.models.dits import nomas_layers as layers

    torch.manual_seed(3)
    for heads, dim, tokens in ((16, 128, 2000), (16, 64, 1500)):
        norm = layers.RMSNorm(dim).cuda().bfloat16()
        norm.weight.normal_(1, 0.1)
        x = torch.randn(1, tokens, heads, dim, device="cuda", dtype=torch.bfloat16) * 3
        angles = torch.randn(tokens, dim, device="cuda")
        freqs = (angles.cos(), angles.sin())
        expected = layers._rotate(
            norm(x).to(torch.bfloat16), *layers._rope_tables(x, freqs)
        )
        assert torch.equal(
            layers.rms_norm_rotate(norm, x, freqs, torch.bfloat16), expected
        )
        assert torch.equal(
            layers.apply_rotary_emb_single(x, freqs),
            layers._rotate(x, *layers._rope_tables(x, freqs)),
        )
    x = torch.randn(1, 3000, 2048, device="cuda") * 2
    shift, scale = torch.randn(2, 1, 2048, device="cuda", dtype=torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        fused = layers.modulate_for_linear(x, shift, scale)
    assert fused.dtype == torch.bfloat16
    assert torch.equal(fused, layers.modulate(x, shift, scale).to(torch.bfloat16))


@pytest.mark.skipif(not is_nvidia_cuda, reason="fused kernels need CUDA")
@torch.inference_mode()
def test_mean_square_fusion_preserves_compiled_rope_and_camera_fallback():
    from sglang.multimodal_gen.runtime.models.dits import nomas_layers as layers

    for dim in (128, 64):
        x = torch.randn(1, 2000, 3, 16, dim, device="cuda", dtype=torch.bfloat16)[
            :, :, 1
        ]
        norm = layers.RMSNorm(dim).cuda().bfloat16()
        norm.weight.normal_(1, 0.1)
        angles = torch.randn(2000, dim, device="cuda")
        freqs = (angles.cos(), angles.sin())
        cos, sin = layers._rope_tables(x, freqs)
        expected = nomas_ops.compiled_exact(layers._norm_rotate)(
            x,
            x.float().square().mean(-1, keepdim=True),
            norm.eps,
            norm.weight,
            cos,
            sin,
            torch.bfloat16,
        )
        assert torch.equal(
            layers.rms_norm_rotate(norm, x, freqs, torch.bfloat16), expected
        )
        if dim == 128:
            assert layers._MEAN_SQUARE.is_verified((x.shape, x.stride(), x.device))
            assert not layers._MEAN_SQUARE.disabled


@pytest.mark.skipif(not is_nvidia_cuda, reason="fused kernels need CUDA")
@torch.inference_mode()
def test_pixelumm_fused_norm_and_swiglu_are_bitwise_exact():
    from sglang.multimodal_gen.runtime.models.vaes import nomas as vae

    torch.manual_seed(9)
    norm = vae.RMSNorm(4096, 1e-6).cuda().bfloat16()
    norm.weight.normal_(1, 0.1)
    x = torch.randn(1, 3000, 4096, device="cuda", dtype=torch.bfloat16) * 3
    xf = x.float()
    expected = norm.weight * (
        xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + norm.eps)
    ).to(x.dtype)
    assert torch.equal(norm(x), expected)
    gate, up = (
        torch.randn(1, 3000, 1024, device="cuda", dtype=torch.bfloat16) * 4
        for _ in range(2)
    )
    assert torch.equal(
        nomas_ops.compiled_exact(vae._silu_mul)(gate, up), F.silu(gate) * up
    )


def test_segment_mask_against_independent_dense_oracle():
    torch.manual_seed(77)
    q, k, v = (torch.randn(1, n, 2, 16) for n in (16, 19, 19))
    plan = NomasAttentionPlan(
        torch.tensor([[True] * 6 + [False] * 2]),
        torch.tensor([[True, False, True]]),
        2,
        4,
        (2, 4, 6),
        ((0, 1, 0), (1, 2, 1)),
        "sdpa",
    )
    expected = torch.zeros(16, 19, dtype=torch.bool)
    expected[:, [0, 2]] = True
    expected[:, 3:13] = True
    expected[:4, 13:15] = True
    expected[4:8, 15:17] = True
    expected[10:12, 13:15] = True
    expected[12:14, 15:17] = True
    result = (
        torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=expected
        )
        .transpose(1, 2)
        .flatten(2)
    )
    result[:, 14:] = 0
    cache = {"k": k[:, :3], "v": v[:, :3]}
    torch.testing.assert_close(
        plan(q, k[:, 3:], v[:, 3:], cache, 3).flatten(2), result, atol=0, rtol=0
    )


requires_hopper = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="FA3 segment attention is enabled on Hopper",
)


@requires_hopper
@torch.inference_mode()
def test_fa3_segment_attention_matches_dense_mask():
    """Visible-prefix FA3 plus per-action LSE merge equals the masked reference."""
    torch.manual_seed(5)
    frames, spatial, text, valid = 6, 64, 96, 72
    # Two history segments: video visible, padding and action tails hidden.
    history = torch.zeros(1, 2 * (frames * spatial + text), dtype=torch.bool)
    for start in (0, frames * spatial + text):
        history[:, start : start + frames * spatial + 20] = True
    history = history.cuda()
    text_mask = (torch.arange(text, device="cuda") < valid)[None]
    # Head [0, 24), action 0 [24, 40), empty action 1, action 2 [40, 72);
    # frames 2-3 are a gap that sees no action text.
    offsets, windows = (24, 40, 40, 72), ((0, 2, 0), (2, 4, -1), (4, 6, 2))
    n, h = frames * spatial + text, history.shape[1]
    q = torch.randn(1, n, 4, 128, device="cuda", dtype=torch.bfloat16)
    k, v = (
        torch.randn(1, h + n, 4, 128, device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    )
    cache = {"k": k[:, :h], "v": v[:, :h]}
    plans = {
        backend: NomasAttentionPlan(
            text_mask, history, frames, spatial, offsets, windows, backend
        )
        for backend in ("fa3", "sdpa")
    }
    expected = plans["sdpa"](
        q.float(),
        k[:, h:].float(),
        v[:, h:].float(),
        {key: x.float() for key, x in cache.items()},
        h,
    )
    actual = plans["fa3"](q, k[:, h:], v[:, h:], cache, h)
    torch.testing.assert_close(actual.float(), expected, atol=1e-2, rtol=1e-2)
    assert not actual[:, frames * spatial + valid :].any()


@torch.inference_mode()
def test_session_commit_reset_isolation_capacity_and_retry():
    model = tiny_model()
    a = NomasLatentSession(model, cache_capacity=32, seed=42, steps=2)
    cond = condition()
    first = a.generate_segment((2, 2, 2), cond)
    assert (
        first.abs().max() > 0
        and a.cache.valid_length == 16
        and a.cache.frame_offset == 2
    )
    assert a.cache.visible[0, :14].all() and not a.cache.visible[0, 14:16].any()
    state = a.generator.get_state().clone()
    before = [{key: x.clone() for key, x in layer.items()} for layer in a.cache.layers]
    with pytest.raises(ValueError, match="shape"):
        a.generate_segment((2, 2, 2), cond, initial_latents=torch.zeros(1))
    assert torch.equal(state, a.generator.get_state()) and a.cache.valid_length == 16
    for old, new in zip(before, a.cache.layers):
        assert all(torch.equal(old[key], new[key]) for key in old)
    second = a.generate_segment((2, 2, 2), cond)
    assert a.cache.valid_length == 32 and a.cache.frame_offset == 4
    assert not torch.equal(first, second)
    history = a.cache.history_mask(True)
    assert not history[:, 10:16].any() and not history[:, 26:32].any()
    assert a.cache.visible[:, 10:14].all()  # reads do not mutate stored visibility
    with pytest.raises(ValueError, match="capacity"):
        a.generate_segment((2, 2, 2), cond)
    a.reset()
    torch.testing.assert_close(
        first, a.generate_segment((2, 2, 2), cond), atol=0, rtol=0
    )


@torch.inference_mode()
def test_invalid_conditions_and_failed_compute_do_not_publish(monkeypatch):
    model = tiny_model()
    session = NomasLatentSession(model, cache_capacity=32, seed=42, steps=2)
    state = session.generator.get_state().clone()
    cond = condition()
    old_forward = model.double_blocks[1].forward
    calls = 0

    def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        # Two successful Euler passes, then fail halfway through cache collection.
        if calls == 3:
            raise RuntimeError("injected layer failure")
        return old_forward(*args, **kwargs)

    monkeypatch.setattr(model.double_blocks[1], "forward", fail)
    with pytest.raises(RuntimeError, match="injected"):
        session.generate_segment((2, 2, 2), cond)
    assert session.cache.valid_length == 0 and not session.cache.visible.any()
    assert torch.equal(state, session.generator.get_state())
    monkeypatch.setattr(model.double_blocks[1], "forward", old_forward)
    assert torch.isfinite(session.generate_segment((2, 2, 2), cond)).all()


@torch.inference_mode()
def test_conditions_are_effective_and_meta_loading_restores_buffers():
    model = tiny_model()
    cond = condition()
    latent = torch.randn(1, 32, 2, 2, 2)
    cache = model.allocate_cache(64)
    kwargs = {
        "hidden_states": latent,
        "timestep": torch.tensor([600.0]),
        "encoder_hidden_states": cond.text_states,
        "text_mask": cond.text_mask,
        "camera_embedding": cond.camera_embedding,
        "camera_has_mask": cond.camera_has_mask,
        "text_offsets": cond.text_offsets,
        "video_windows": cond.video_windows,
        "cache": cache,
    }
    baseline, entries = model.predict(**kwargs, collect_cache=True)
    assert baseline.abs().max() > 0.01
    for name in ("hidden_states", "encoder_hidden_states", "camera_embedding"):
        changed, _ = model.predict(**(kwargs | {name: kwargs[name] + 0.5}))
        assert not torch.equal(baseline, changed), name
    no_camera, _ = model.predict(**(kwargs | {"camera_has_mask": torch.zeros(1)}))
    assert not torch.equal(baseline, no_camera)
    cache.commit(entries, cond.text_mask, 8, 2, 2)
    history, _ = model.predict(**kwargs)
    assert not torch.equal(baseline, history)
    cache.reset()
    with torch.device("meta"):
        restored = NomasTransformer3DModel(
            NomasConfig(arch_config=model.config), attention_backend="sdpa"
        )
    restored.load_state_dict(model.state_dict(), strict=True, assign=True)
    restored.post_load_weights()
    restored.eval().requires_grad_(False)
    result, _ = restored.predict(**kwargs)
    torch.testing.assert_close(result, baseline, atol=0, rtol=0)


@pytest.mark.parametrize(
    "mask,offsets,windows",
    [
        ([[False] * 8], None, None),
        ([[True, False] * 4], None, None),
        ([[True] * 8], (2, 5, 7), ((0, 2, 0),)),
        ([[True] * 8], (2, 5, 8), ((0, 1, 0),)),
        ([[True] * 8], (2, 5, 8), ((0, 2, 5),)),
    ],
)
def test_invalid_attention_layout_rejected(mask, offsets, windows):
    with pytest.raises(ValueError):
        NomasAttentionPlan(
            torch.tensor(mask),
            torch.zeros(1, 0, dtype=torch.bool),
            2,
            4,
            offsets,
            windows,
            "sdpa",
        )


def test_registration_cli_routing_and_full_parameter_count():
    from sglang.cli.utils import get_is_diffusion_model
    from sglang.multimodal_gen.runtime.models.registry import (
        _discover_and_register_models,
    )

    # The official repo has no model_index.json; detection relies on the registry.
    assert get_is_diffusion_model("tencent/Hy-Nomas")
    assert "NomasTransformer3DModel" in _discover_and_register_models()
    with torch.device("meta"):
        model = NomasTransformer3DModel(NomasConfig())
    assert sum(p.numel() for p in model.parameters()) == 8_553_434_592


@pytest.mark.skipif(not is_nvidia_cuda, reason="CUDA FlexAttention")
@torch.inference_mode()
def test_growing_history_across_twelve_segments():
    # Exercise more distinct history lengths than Dynamo's default recompile
    # limit; an eager fallback would materialize a dense mask on long rollouts.
    model = tiny_model("cuda", "flex").bfloat16()
    session = NomasLatentSession(model, cache_capacity=192, seed=42, steps=1)
    cond = condition("cuda", torch.bfloat16)
    for _ in range(12):
        assert torch.isfinite(session.generate_segment((2, 2, 2), cond)).all()
    assert session.cache.valid_length == 192 and session.cache.frame_offset == 24


@torch.inference_mode()
def test_final_segment_skips_cache_forward_and_noise(monkeypatch):
    model = tiny_model()
    calls = []
    predict = model.predict

    def record(*args, **kwargs):
        calls.append(kwargs.get("collect_cache", False))
        return predict(*args, **kwargs)

    monkeypatch.setattr(model, "predict", record)
    cached = NomasLatentSession(model, cache_capacity=16, seed=9, steps=2)
    final = NomasLatentSession(model, cache_capacity=0, seed=9, steps=2)
    initial = torch.randn(1, 32, 2, 2, 2)
    before = final.generator.get_state().clone()
    actual = final.generate_segment(
        (2, 2, 2), condition(), initial_latents=initial, cache_segment=False
    )
    assert calls == [False, False]
    assert final.cache.valid_length == 0 and final.cache.frame_offset == 0
    assert torch.equal(before, final.generator.get_state())
    expected = cached.generate_segment((2, 2, 2), condition(), initial_latents=initial)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert calls[-3:] == [False, False, True]
    with pytest.raises(RuntimeError, match="ended the session"):
        final.generate_segment((2, 2, 2), condition(), cache_segment=False)
    final.reset()
    torch.testing.assert_close(
        final.generate_segment(
            (2, 2, 2), condition(), initial_latents=initial, cache_segment=False
        ),
        actual,
        atol=0,
        rtol=0,
    )


@torch.inference_mode()
def test_action_head_only_without_intra_segment_windows():
    from msgspec.structs import replace

    model = tiny_model()
    session = NomasLatentSession(model, cache_capacity=16, seed=3, steps=1)
    cond = replace(condition(), text_offsets=None, video_windows=None, action_start=2)
    session.generate_segment((2, 2, 2), cond)
    history = session.cache.history_mask(True)
    assert history[0, :10].all()
    assert not history[0, 10:].any()
    assert session.cache.history_mask(False)[0, 10:14].all()


@torch.inference_mode()
def test_stale_segment_context_rejected_before_prediction():
    from msgspec.structs import replace

    device = "cuda" if is_nvidia_cuda else "cpu"
    model = tiny_model(device)
    cond = condition(device)
    cache = model.allocate_cache(0)
    latent = torch.zeros(1, 32, 2, 2, 2, device=device)
    timestep = torch.ones(1, device=device)
    context = model.prepare_segment_context(latent, cond.text_mask, cache)
    for stale in (
        replace(context, shape=(2, 2, 3)),
        replace(context, history_length=1),
        replace(context, frame_offset=1),
    ):
        with pytest.raises(ValueError, match="stale Nomas segment context"):
            model.predict(
                latent,
                timestep,
                cond.text_states,
                cond.text_mask,
                cache=cache,
                _context=stale,
            )
        if is_nvidia_cuda:
            runner = model.offline_graph(warmup=True)
            with pytest.raises(ValueError, match="stale Nomas segment context"):
                runner.predict(latent, timestep, cond, stale, warmup=False, cache=cache)


@pytest.mark.parametrize("evict", [False, True])
@torch.inference_mode()
def test_segment_context_reuse_matches_rebuilding_every_prediction(monkeypatch, evict):
    model = tiny_model()
    cond = condition()
    options = {
        "cache_capacity": 32,
        "seed": 7,
        "steps": 3,
        "max_cache_segments": 1 if evict else None,
    }
    reference = NomasLatentSession(model, **options)
    optimized = NomasLatentSession(model, **options)
    for session in (reference, optimized):
        session.generate_segment((2, 2, 2), cond, evict=evict)
    predict = model.predict

    def rebuild(*args, **kwargs):
        kwargs.pop("_context", None)
        kwargs.pop("_camera_residuals", None)
        return predict(*args, **kwargs)

    monkeypatch.setattr(model, "predict", rebuild)
    expected, expected_trace = reference.generate_segment(
        (2, 2, 2), cond, evict=evict, return_trace=True
    )
    monkeypatch.setattr(model, "predict", predict)
    prepare = model.prepare_segment_context
    contexts = []

    def record(*args, **kwargs):
        context = prepare(*args, **kwargs)
        contexts.append(context)
        return context

    monkeypatch.setattr(model, "prepare_segment_context", record)
    actual, trace = optimized.generate_segment(
        (2, 2, 2), cond, evict=evict, return_trace=True
    )
    assert len(contexts) == (2 if evict else 1)
    if evict:
        assert contexts[0].rope is contexts[1].rope
        assert contexts[0].history_length == 16
        assert contexts[1].history_length == 0
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for actual_step, expected_step in zip(trace, expected_trace, strict=True):
        for key in ("prediction", "latent"):
            torch.testing.assert_close(
                actual_step[key], expected_step[key], atol=0, rtol=0
            )
    for actual_layer, expected_layer in zip(
        optimized.cache.layers, reference.cache.layers, strict=True
    ):
        for key in ("k", "v"):
            torch.testing.assert_close(
                actual_layer[key], expected_layer[key], atol=0, rtol=0
            )
    assert torch.equal(optimized.generator.get_state(), reference.generator.get_state())


def test_latent_shapes_and_batching():
    config = NomasPipelineConfig()
    request = SimpleNamespace(height=64, width=96, num_frames=48, guidance_scale=1)
    assert config.prepare_latent_shape(request, 1, 12) == (1, 32, 12, 2, 3)
    request.num_frames = 49
    assert config.prepare_latent_shape(request, 1, 13) == (1, 32, 13, 2, 3)
    request.num_frames = 48
    with pytest.raises(ValueError, match="batch size"):
        config.prepare_latent_shape(request, 2, 12)
    assert not config.supports_dynamic_batching()


@pytest.mark.parametrize("overrides", [{}, {"generator_device": "cuda"}])
def test_http_requests_keep_nomas_fields_and_cpu_noise(monkeypatch, overrides):
    from sglang.multimodal_gen.configs.sample.nomas import NomasSamplingParams
    from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
    from sglang.multimodal_gen.runtime.entrypoints.openai import video_api
    from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
        VideoGenerationsRequest,
    )
    from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
        request_model_kwargs,
    )

    request = VideoGenerationsRequest(
        prompt="road",
        seed=42,
        num_frames=17,
        segments=[{"frames": 17, "caption": "road"}],
        prompt_format="json",
        **overrides,
    )
    monkeypatch.setattr(video_api, "get_global_server_args", lambda: SimpleNamespace())
    monkeypatch.setattr(
        video_api, "resolve_sampling_params_cls", lambda _: NomasSamplingParams
    )
    monkeypatch.setattr(
        video_api, "build_sampling_params", lambda request_id, **kwargs: kwargs
    )
    kwargs = video_api._build_video_sampling_params("nomas-http", request)
    assert kwargs["generator_device"] == "cpu"
    assert kwargs["seed"] == 42
    assert kwargs["segments"] == [{"frames": 17, "caption": "road"}]
    assert kwargs["prompt_format"] == "json"
    # Nomas-only fields reach Nomas sampling params and no other model's.
    values = {
        "continuation_prompts": ["turn left"],
        "prompt_format": "plain",
        "norm_extrinsics": torch.eye(4).repeat(17, 1, 1).tolist(),
    }
    request = VideoGenerationsRequest(prompt="road", extra_body=values)
    assert request_model_kwargs(request, NomasSamplingParams, "video") == values
    assert request_model_kwargs(request, SamplingParams, "video") == {}


def test_text_mask_and_skip_layer_contract():
    mask = torch.tensor([[1, 1, 1, 1, 0]])
    hidden = tuple(torch.full((1, 5, 8), i, dtype=torch.float32) for i in range(5))
    emb, out_mask = nomas_postprocess_text(
        SimpleNamespace(hidden_states=hidden),
        {"attention_mask": mask, "nomas_crop_start": torch.tensor(2)},
    )
    assert emb.shape == (1, 3, 8)
    assert (emb == 2).all()
    assert out_mask.tolist() == [[1, 1, 0]]


def test_segment_text_dedup_includes_continuations_and_copies_conditions():
    from sglang.multimodal_gen.configs.sample.nomas import NomasSamplingParams
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.nomas.stages import (
        NomasTextEncodingStage,
    )

    stage = object.__new__(NomasTextEncodingStage)
    args = SimpleNamespace(pipeline_config=NomasPipelineConfig())
    a = Req(sampling_params=NomasSamplingParams(prompt="road", num_frames=48))
    b = Req(
        sampling_params=NomasSamplingParams(
            prompt="road", num_frames=48, continuation_prompts=["turn left"]
        )
    )
    assert stage.build_dedup_fingerprint(a, args) != stage.build_dedup_fingerprint(
        b, args
    )
    a.extra["nomas_conditions"] = ["sentinel"]
    stage.copy_deduplicated_outputs(a, b)
    assert b.extra["nomas_conditions"] == ["sentinel"]
    assert b.extra["nomas_conditions"] is not a.extra["nomas_conditions"]


def test_pixelumm_window_boundaries_and_config_rejection():
    assert window_starts(8, 10, 5) == [0]
    assert window_starts(12, 10, 5) == [0, 2]
    assert window_starts(21, 10, 5) == [0, 5, 10, 11]
    assert {f.name for f in fields(GenExpertArch)} <= {
        f.name for f in fields(NomasVAEArchConfig)
    }
    for kwargs in (
        {"temporal_overlap_latents": 10},
        {"num_steps": 0},
        {"denoising_step_list": (0.9, 0.95), "num_steps": 2},
    ):
        with pytest.raises(ValueError):
            NomasVAEArchConfig(**kwargs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA fusion")
@pytest.mark.parametrize(
    "tokens,heads,batch", [(17, 8, 1), (1025, 32, 1), (2049, 8, 2)]
)
@torch.inference_mode()
def test_pixelumm_fused_qk_norm_mrope_is_bitwise_exact(tokens, heads, batch):
    from sglang.multimodal_gen.runtime.models.vaes.nomas import (
        GenAttention,
        apply_mrope,
    )

    torch.manual_seed(831)
    attention = GenAttention(GenExpertArch(hidden_size=128)).cuda().bfloat16()
    attention.q_norm_t.weight.normal_()
    attention.q_norm_hw.weight.normal_()
    x = torch.randn(batch, tokens, heads, 128, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(1, tokens, 1, 128, device="cuda")
    cos, sin = angles.cos(), angles.sin()
    normalized = attention._split_norm(
        x.float(), attention.q_norm_t, attention.q_norm_hw
    )
    expected = apply_mrope(normalized, cos, sin, (64, 32, 32)).to(x.dtype)
    actual = attention._prepare_qk(
        x, cos, sin, attention.q_norm_t, attention.q_norm_hw, x.dtype
    )
    assert torch.equal(actual, expected)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA",
)
@torch.inference_mode()
def test_pixelumm_mrope_fusion_matches_compiled_reference_and_fallback(monkeypatch):
    from sglang.kernels import ops
    from sglang.kernels.arch import current_arch
    from sglang.kernels.ops.diffusion import BitExactFusionGate
    from sglang.multimodal_gen.runtime.models.vaes import nomas

    if not current_arch().is_sm_at_least(10):
        pytest.skip("fusion requires SM100+")
    gate = BitExactFusionGate("test Nomas VAE MRoPE", per_signature=True)
    monkeypatch.setattr(nomas, "_QK_MROPE_FUSION", gate)
    kernel = ops.diffusion.fused_nomas_qk_norm_mrope
    calls = []

    def counted(*args):
        calls.append(args[0].shape)
        return kernel(*args)

    monkeypatch.setattr(ops.diffusion, "fused_nomas_qk_norm_mrope", counted)
    torch.manual_seed(831)
    for dim, batch, tokens, heads in (
        (128, 1, 16384, 32),
        (128, 2, 36, 8),
        (64, 2, 36, 8),
    ):
        attention = (
            nomas.GenAttention(nomas.GenExpertArch(hidden_size=128, head_dim=dim))
            .cuda()
            .bfloat16()
        )
        attention.q_norm_t.weight.normal_()
        attention.q_norm_hw.weight.normal_()
        x = torch.randn(batch, 35200, heads, dim, device="cuda", dtype=torch.bfloat16)[
            :, :tokens
        ]
        cos, sin = nomas.mrope_tables(attention.arch, (10, 44, 80), "cuda")
        cos, sin = cos[:, :tokens], sin[:, :tokens]
        half = dim // 2
        expected = nomas_ops.compiled_exact(nomas._qk_norm_mrope)(
            x,
            nomas._mean_square(x[..., :half]),
            nomas._mean_square(x[..., half:]),
            attention.q_norm_t.eps,
            attention.q_norm_t.weight,
            attention.q_norm_hw.weight,
            cos,
            sin,
            attention.arch.rope_sections,
            x.dtype,
        )
        before = len(calls)
        actual = attention._prepare_qk(
            x, cos, sin, attention.q_norm_t, attention.q_norm_hw, x.dtype
        )
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        assert (len(calls) > before) == (dim == 128)
    assert gate.verified_sigs and not gate.disabled


def test_scheduler_loader_uses_effective_shift(tmp_path):

    from sglang.multimodal_gen.runtime.loader.component_loaders.scheduler_loader import (
        SchedulerLoader,
    )
    from sglang.multimodal_gen.runtime.pipelines.nomas_pipeline import NomasPipeline

    (tmp_path / "scheduler_config.json").write_text(
        json.dumps(
            {
                "_class_name": "FlowMatchEulerDiscreteScheduler",
                "shift": 1.0,
                "num_train_timesteps": 1000,
            }
        )
    )
    config = NomasPipelineConfig()
    args = SimpleNamespace(pipeline_config=config)
    scheduler = SchedulerLoader().load_customized(str(tmp_path), args)
    assert scheduler.config.shift == 1 and scheduler.shift == 5
    encoder = SimpleNamespace(
        config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=3584))
    )
    pipeline = SimpleNamespace(
        get_module={"scheduler": scheduler, "text_encoder": encoder}.__getitem__
    )
    NomasPipeline.initialize_pipeline(pipeline, args)
    scheduler.set_timesteps(sigmas=config.prepare_sigmas(None, 8))
    sigma = torch.linspace(1, 0, 9)
    torch.testing.assert_close(
        scheduler.sigmas, 5 * sigma / (1 + 4 * sigma), atol=0, rtol=0
    )
    scheduler.set_shift(1)
    with pytest.raises(ValueError, match="effective shift"):
        NomasPipeline.initialize_pipeline(pipeline, args)


def test_event_plan_and_budget():
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.nomas.request_validation import (
        check_cache_budget,
        plan_segments,
    )

    events = [{"frames": 17, "caption": "first"}, {"frames": 32, "caption": "second"}]
    plan = plan_segments(49, "unused", events, None, 10)
    assert [(s.start, s.end, s.caption) for s in plan] == [
        (0, 4, "first"),
        (4, 13, "second"),
    ]
    with pytest.raises(ValueError, match="sum of segment"):
        plan_segments(48, "unused", events, None, 10)
    with pytest.raises(ValueError, match="empty latent"):
        plan_segments(2, "unused", [{"frames": 1, "caption": "a"}] * 2, None, 10)
    config = NomasPipelineConfig()
    assert check_cache_budget(config, 10080) == 4459069440
    with pytest.raises(ValueError, match="KV requires"):
        check_cache_budget(config, 10080 * 20)
    with pytest.raises(ValueError, match="KV requires"):
        check_cache_budget(config, 10080, free_bytes=9 * 2**30)


def test_free_bytes_counts_freed_memory_held_by_the_allocator(monkeypatch):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.nomas.stages import (
        _free_bytes,
    )

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (10, 100))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 50)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 20)
    assert _free_bytes(torch.device("cuda", 0)) == 40


@pytest.mark.parametrize(
    "frames, flush, ok", [(13, False, True), (17, False, False), (4, True, True)]
)
def test_sequence_parallel_indivisible_segment_rejected_by_input_validation(
    monkeypatch, frames, flush, ok
):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.nomas import (
        stages,
    )
    from sglang.multimodal_gen.runtime.realtime.nomas import NOMAS_FLUSH_CONDITION

    monkeypatch.setattr(
        stages.RealtimeInputValidationStage, "forward", lambda self, batch, args: batch
    )
    # 352x640 is 220 tokens per latent frame: 4 latents split over 8 ranks, 5 do not.
    monkeypatch.setattr(stages, "get_ulysses_ctx", lambda: (8, 0))
    batch = SimpleNamespace(
        height=352,
        width=640,
        num_frames=frames,
        prompt="road",
        segments=None,
        continuation_prompts=None,
        prompt_format="plain",
        condition_inputs={NOMAS_FLUSH_CONDITION: flush},
        session=None,
        extra={},
    )
    args = SimpleNamespace(pipeline_config=NomasPipelineConfig())
    stage = object.__new__(stages.NomasInputValidationStage)
    if ok:
        stage.forward(batch, args)
    else:
        with pytest.raises(ValueError, match="sequence-parallel"):
            stage.forward(batch, args)


@torch.inference_mode()
def test_camera_chunk_of_one_reads_each_frames_value_without_attention(monkeypatch):
    module = tiny_model().action_modules[0]
    assert module.chunk_size == 1
    x, camera = torch.randn(1, 12, 256), torch.randn(1, 3, 64)  # 3 frames x 4 tokens
    _, value = (
        module.keyboard_attn_kv(module.keyboard_embed(camera))
        .view(1, 3, 2, 16, 64)
        .unbind(2)
    )
    q, k = torch.randn(1, 12, 16, 64), torch.randn(1, 3, 16, 64)
    attended = torch.cat(
        [
            F.scaled_dot_product_attention(
                q[:, 4 * f : 4 * f + 4].transpose(1, 2),
                k[:, f : f + 1].transpose(1, 2),
                value[:, f : f + 1].transpose(1, 2),
            )
            .transpose(1, 2)
            .flatten(2)
            for f in range(3)
        ],
        dim=1,
    )
    expected = x + module.proj_keyboard(attended)

    def unused(*args):
        raise AssertionError("a one-key softmax needs no query")

    monkeypatch.setattr(module.img_attn_q, "forward", unused)
    torch.testing.assert_close(
        module(x, camera, 4, None), expected, atol=1e-6, rtol=1e-6
    )
    # A sequence-parallel rank holds a token slice that starts mid-frame.
    torch.testing.assert_close(
        module(x[:, 5:11], camera, 4, None, token_offset=5),
        expected[:, 5:11],
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_camera_residual_preserves_block_strides_and_dtype(dtype):
    img = torch.randn(1, 24, 15, dtype=torch.bfloat16).transpose(1, 2)
    values = torch.randn(1, 3, 24, dtype=dtype)
    expected = img + values.repeat_interleave(5, dim=1)
    actual = _add_camera_residual(img, values)
    assert actual.stride() == img.stride()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_camera_residuals_are_rebuilt_for_each_segment():
    from msgspec.structs import replace

    model = tiny_model()
    first = condition()
    second = replace(
        first, camera_embedding=-first.camera_embedding, camera_has_mask=None
    )

    def run():
        session = NomasLatentSession(model, cache_capacity=32, seed=7, steps=3)
        cached = session.generate_segment((2, 2, 2), first)
        final = session.generate_segment((2, 2, 2), second, cache_segment=False)
        return cached, final

    with patch.object(model, "prepare_camera_residuals", return_value=None):
        expected = run()
    projection = model.action_modules[0].proj_keyboard
    with patch.object(projection, "forward", wraps=projection.forward) as calls:
        actual = run()
    assert calls.call_count == 2
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_action_windows_and_camera_gate_follow_upstream():
    """Malformed action timing must degrade to full attention, not reject the
    request, and a camera-on segment must not carry a gate mask."""
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.nomas.request_validation import (
        action_video_windows,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.nomas.stages import (
        segment_camera_condition,
    )

    drive = {"start_time": 0, "end_time": "00:00.5"}
    turn = {"start_time": 0.5, "end_time": 1}
    split, tail_gap = ((0, 3, 0), (3, 6, 1)), ((0, 3, 0), (3, 6, -1))
    for actions, expected in (
        ([drive, turn], split),
        # A null timestamp is 0 seconds upstream; here it empties the second span.
        ([drive, {"start_time": 0.5, "end_time": None}], tail_gap),
        ([drive], tail_gap),
        ([{"start_time": 0, "end_time": 9}], None),
        ([drive, {"start_time": 0.25, "end_time": 1}], None),
        ([drive, {"action": "no timing"}], None),
        ([{"start_time": 1, "end_time": 0.5}], None),
    ):
        assert action_video_windows(actions, 6, 24) == expected, actions

    plain = NomasSegmentCondition(
        torch.zeros(1, 2, 4), torch.ones(1, 2, dtype=torch.bool)
    )
    assert segment_camera_condition(plain, None, 0, 2) is plain
    sliced = segment_camera_condition(plain, torch.arange(5.0).view(1, 5, 1), 1, 3)
    assert sliced.camera_embedding.flatten().tolist() == [1.0, 2.0]
    assert sliced.camera_has_mask is None


@pytest.mark.parametrize("online", [False, True])
def test_latent_preparation_preserves_offline_noise_and_skips_online_draw(online):
    from sglang.multimodal_gen.configs.sample.nomas import NomasSamplingParams
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
    from sglang.multimodal_gen.runtime.pipelines_core.stages.latent_preparation import (
        LatentPreparationStage,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.nomas.stages import (
        NomasLatentPreparationStage,
    )

    config = NomasPipelineConfig()
    args = SimpleNamespace(pipeline_config=config)
    scheduler = FlowMatchEulerDiscreteScheduler(shift=5.0)

    def request():
        batch = Req(
            sampling_params=NomasSamplingParams(
                prompt="road",
                num_frames=17,
                height=64,
                width=64,
            )
        )
        batch.generator = torch.Generator().manual_seed(42)
        batch.prompt_embeds = [torch.zeros(1, 8, 128)]
        return batch

    batch = request()
    before = batch.generator.get_state()
    if online:
        batch.session = SimpleNamespace()
    result = NomasLatentPreparationStage(scheduler, None).forward(batch, args)
    assert result.latents.shape == (1, 32, 5, 2, 2)
    if online:
        assert torch.equal(result.generator.get_state(), before)
        assert (
            result.latents.untyped_storage().nbytes() == result.latents.element_size()
        )
    else:
        expected = LatentPreparationStage(scheduler, None).forward(request(), args)
        torch.testing.assert_close(result.latents, expected.latents, atol=0, rtol=0)
        assert torch.equal(result.generator.get_state(), expected.generator.get_state())


def test_offline_request_with_several_outputs_runs_one_sample_per_output():
    from sglang.multimodal_gen.configs.sample.nomas import NomasSamplingParams
    from sglang.multimodal_gen.runtime.pipelines_core.executors.sync_executor import (
        SyncExecutor,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.nomas.stages import (
        NomasInputValidationStage,
        NomasLatentPreparationStage,
    )

    args = SimpleNamespace(
        pipeline_config=NomasPipelineConfig(), enable_cfg_parallel=False
    )
    stages = [
        object.__new__(NomasInputValidationStage),
        NomasLatentPreparationStage(FlowMatchEulerDiscreteScheduler(shift=5.0), None),
    ]
    executor = object.__new__(SyncExecutor)
    executor.execute_group = lambda stages, batches, server_args: [
        stages[0].forward(batch, server_args) for batch in batches
    ]
    executor.execute = lambda stages, batch, server_args: stages[0].forward(
        batch, server_args
    )

    def run(num_outputs):
        batch = Req(
            sampling_params=NomasSamplingParams(
                request_id="job",
                prompt="road",
                num_frames=17,
                height=64,
                width=64,
                seed=42,
                num_outputs_per_prompt=num_outputs,
            )
        )
        batch.prompt_embeds = [torch.zeros(1, 8, 128)]
        return list(executor.execute_group_sequentially(stages, [batch], args))

    (single,) = run(1)
    outputs = run(2)
    assert [getattr(out, "error", None) for out in outputs] == [None, None]
    assert [out.seed for out in outputs] == [42, 43]
    assert [out.latents.shape for out in outputs] == [(1, 32, 5, 2, 2)] * 2
    torch.testing.assert_close(outputs[0].latents, single.latents, atol=0, rtol=0)
    assert not torch.equal(outputs[0].latents, outputs[1].latents)


def _fp8_linear(in_features, out_features, device=None, quant_config=None):
    with torch.device(device or "cpu"):
        return Fp8Linear(
            in_features,
            out_features,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=quant_config
            or Fp8Config(
                is_checkpoint_fp8_serialized=True,
                weight_block_size=[128, 128],
                activation_block_size=(128, 128),
            ),
        )


@pytest.mark.skipif(
    not is_nvidia_cuda or torch.cuda.get_device_capability() < (8, 9),
    reason="requires NVIDIA SM89+ FP8 tensor cores",
)
@pytest.mark.parametrize("tokens", [1, 127, 128, 129, 257])
@torch.inference_mode()
def test_pixelumm_fp8_linear_quantized_reference(tokens):

    torch.manual_seed(17)
    layer = _fp8_linear(256, 256, device="cuda").eval()
    weight = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16) / 16
    layer.weight.data, weight_scales = _quantize_block_fp8_activation(weight)
    layer.weight_scale_inv.data = weight_scales[::128].contiguous()
    # Noncontiguous, higher-rank input also exercises flatten/reshape behavior.
    x = torch.randn(1, 256, tokens, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    output = layer(x)
    q, scales = _quantize_block_fp8_activation(x.reshape(tokens, 256))
    a = q.float() * scales.repeat_interleave(128, dim=1)
    b = layer.weight.float() * layer.weight_scale_inv.repeat_interleave(
        128, dim=0
    ).repeat_interleave(128, dim=1)
    reference = (a @ b.T).bfloat16().reshape(1, tokens, 256)
    assert output.dtype == torch.bfloat16
    # FP8 GEMM scales each K block before FP32 accumulation; BF16 rounding
    # can differ from multiplying fully dequantized operands once.
    torch.testing.assert_close(output, reference, rtol=0.008, atol=0.008)


@pytest.mark.skipif(
    not is_nvidia_cuda or torch.cuda.get_device_capability() < (8, 9),
    reason="requires NVIDIA SM89+ FP8 tensor cores",
)
@torch.inference_mode()
def test_pixelumm_fp8_gate_up_share_only_the_current_input():
    torch.manual_seed(17)
    gate = _fp8_linear(256, 256, "cuda").eval()
    up = _fp8_linear(256, 128, "cuda", gate.quant_method.quant_config).eval()
    for layer in (gate, up):
        weight = torch.randn_like(layer.weight, dtype=torch.bfloat16)
        layer.weight.data, scales = _quantize_block_fp8_activation(weight)
        layer.weight_scale_inv.data = scales[::128].contiguous()

    x = torch.randn(2, 256, 65, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    quantizer = _quantize_block_fp8_activation
    with patch(
        f"{quantizer.__module__}.{quantizer.__name__}", wraps=quantizer
    ) as quant:

        def check(value, expected_calls):
            reference = gate(value), up(value)
            quant.reset_mock()
            result = gate.project_pair(value, up)
            assert quant.call_count == expected_calls
            for actual, expected in zip(result, reference, strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        check(x, 1)
        check(x + 1, 1)
        check(x, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            check(x.float(), 1)
            check(x[:, :0].float(), 0)
        with up.register_forward_pre_hook(lambda _, args: (args[0] + 1,)):
            check(x, 2)
        up.train()
        with pytest.raises(RuntimeError, match="requires eval"):
            gate.project_pair(x, up)


@pytest.mark.skipif(not is_nvidia_cuda, reason="requires CUDA transfers")
@pytest.mark.parametrize("non_blocking", [False, True])
def test_fp8_transfer_preserves_bytes_and_blocking_semantics(non_blocking):
    model = torch.nn.Sequential(_fp8_linear(256, 256)).eval()
    layer = model[0]
    layer.weight.data = torch.randn(256, 256).to(torch.float8_e4m3fn).pin_memory()
    layer.weight_scale_inv.data = torch.full((2, 2), 0.01003).pin_memory()
    expected = {name: value.clone() for name, value in model.named_parameters()}
    stream = torch.cuda.Stream()
    previous_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error" if non_blocking else "warn")
        # observe the copy's synchronization directly, independent of runner speed
        expected_sync = (
            nullcontext()
            if non_blocking
            else pytest.warns(
                UserWarning, match="called a synchronizing CUDA operation"
            )
        )
        with torch.cuda.stream(stream), expected_sync:
            model.to("cuda", dtype=torch.bfloat16, non_blocking=non_blocking)
    finally:
        torch.cuda.set_sync_debug_mode(previous_mode)
    stream.synchronize()
    for name, value in model.named_parameters():
        assert value.is_cuda
        assert value.dtype == expected[name].dtype
        assert torch.equal(
            value.cpu().view(torch.uint8), expected[name].view(torch.uint8)
        )
    model.cpu().bfloat16().half().float()
    for name, value in model.named_parameters():
        assert value.dtype == expected[name].dtype
        assert torch.equal(value.view(torch.uint8), expected[name].view(torch.uint8))


@pytest.fixture
def checkpoint(tmp_path):
    checkpoint = SimpleNamespace(path=tmp_path / "model.safetensors")
    checkpoint.config = NomasVAEConfig(
        arch_config=NomasVAEArchConfig(
            hidden_size=128,
            intermediate_size=256,
            num_layers=1,
            num_heads=4,
            num_kv_heads=2,
            head_dim=32,
        )
    )
    checkpoint.original = NomasPixelUMMDecoder(checkpoint.config).bfloat16().eval()
    checkpoint.state = dict(checkpoint.original.state_dict())
    checkpoint.sources = []
    for name in checkpoint.original.fp8_quantized_layer_names():
        weight = checkpoint.state.pop(name + ".weight")
        checkpoint.state[name + ".fp8_weight"] = weight.to(torch.float8_e4m3fn)
        checkpoint.state[name + ".fp8_scale"] = torch.full(
            (weight.shape[0] // 128, weight.shape[1] // 128), 0.01003
        )
        checkpoint.sources.append(name + ".weight")
    # Official complete files contain an encoder unused by generation.
    checkpoint.state["encoder.project_in.conv.conv.bias"] = torch.zeros(
        32, dtype=torch.bfloat16
    )
    checkpoint.metadata = {
        "format": FP8_CHECKPOINT_FORMAT,
        "block_size": "128",
        "weight_dtype": "float8_e4m3fn",
        "scale_dtype": "float32",
        "unquantized_float_dtype": "bfloat16",
        "quantized_layers": "5",
        "quantized_source_keys": json.dumps(checkpoint.sources),
    }

    def load(
        direct=False,
        model_cls=NomasPixelUMMDecoder,
        runtime_device="cuda:0",
        capability=(8, 9),
        hip=None,
    ):
        save_file(checkpoint.state, checkpoint.path, metadata=checkpoint.metadata)
        pipeline = SimpleNamespace(
            vae_config=checkpoint.config,
            vae_precision="bf16",
            native_only_components=("vae",),
        )
        args = SimpleNamespace(
            pipeline_config=pipeline,
            component_precisions={},
            component_weights_paths={},
            model_paths={},
            should_direct_gpu_weight_load_component=lambda _: direct,
            should_start_component_on_cpu=lambda _: True,
        )
        loader = VAELoader()
        # The config file is external to the weights-only release.
        with (
            patch(
                "sglang.multimodal_gen.runtime.loader.component_loaders.vae_loader.get_diffusers_component_config",
                return_value={"_class_name": "NomasPixelUMMDecoder"},
            ),
            patch.object(loader, "target_device", return_value=torch.device("cpu")),
            # These tests materialize on CPU while emulating the execution GPU.
            patch(
                "sglang.multimodal_gen.runtime.loader.checkpoints.nomas.get_local_torch_device",
                return_value=torch.device(runtime_device),
            ),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_capability", return_value=capability),
            patch("torch.version.hip", hip),
            patch(
                "sglang.multimodal_gen.runtime.loader.component_loaders.vae_loader.ModelRegistry.resolve_model_cls",
                return_value=(model_cls, None),
            ),
        ):
            return loader.load_customized(str(checkpoint.path), args, "vae").eval()

    checkpoint.load = load
    return checkpoint


@pytest.mark.parametrize("direct", [False, True])
def test_complete_checkpoint_load_and_offload_dtype_roundtrip(checkpoint, direct):
    """Meta assignment must retain FP8/FP32 and ignore only the unused encoder."""

    # Inherited checkpoint hooks must work for registered model aliases too.
    class AliasedPixelUMMDecoder(NomasPixelUMMDecoder):
        pass

    model = checkpoint.load(direct, model_cls=AliasedPixelUMMDecoder)
    model.bfloat16().to("cpu")
    state = model.state_dict()
    assert not any(t.is_meta for t in state.values())
    for name, value in state.items():
        source = name.replace(".weight_scale_inv", ".fp8_scale")
        if source not in checkpoint.state:
            source = name.removesuffix(".weight") + ".fp8_weight"
        expected = checkpoint.state[source if source in checkpoint.state else name]
        assert value.dtype == expected.dtype
        torch.testing.assert_close(value.float(), expected.float(), rtol=0, atol=0)
    assert sum(isinstance(m, Fp8Linear) for m in model.modules()) == 5


@pytest.mark.parametrize(
    "runtime_device,capability,hip",
    [
        ("cpu", (8, 9), None),
        ("cuda:0", (8, 0), None),
    ],
)
def test_fp8_rejects_unsupported_execution_device_before_model_creation(
    checkpoint, runtime_device, capability, hip
):
    """Unsupported FP8 execution must fail at load, before allocating the VAE."""
    with patch(
        "sglang.multimodal_gen.runtime.loader.component_loaders.vae_loader.initialize_model",
        side_effect=AssertionError("VAE must not be allocated on unsupported hardware"),
    ):
        with pytest.raises(RuntimeError, match="NVIDIA CUDA GPU with SM89"):
            checkpoint.load(
                runtime_device=runtime_device, capability=capability, hip=hip
            )


def test_fp8_loads_in_bf16_where_the_block_gemm_is_missing(checkpoint):
    """A ROCm part without FP8 matrix cores decodes instead of failing."""
    with (
        patch(
            "sglang.multimodal_gen.runtime.loader.checkpoints.nomas.block_fp8_gemm_supported",
            return_value=False,
        ),
        patch(
            "sglang.multimodal_gen.runtime.layers.quantization.fp8.block_fp8_gemm_supported",
            return_value=False,
        ),
    ):
        model = checkpoint.load(runtime_device="cuda:0", capability=(9, 0), hip="6.4")
    layers = [m for m in model.modules() if isinstance(m, Fp8Linear)]
    assert len(layers) == 5
    assert all(m.quant_method.use_dequantized_weight for m in layers)


def test_rejects_missing_scale_and_invalid_scale_values(checkpoint):
    """Partial or corrupt serialized blocks must fail before inference."""
    name = checkpoint.sources[0].removesuffix(".weight") + ".fp8_scale"
    scale = checkpoint.state.pop(name)
    save_file(checkpoint.state, checkpoint.path, metadata=checkpoint.metadata)
    with pytest.raises(ValueError, match="Incomplete"):
        inspect_nomas_fp8_checkpoint([checkpoint.path])
    checkpoint.state[name] = scale.fill_(float("nan"))
    save_file(checkpoint.state, checkpoint.path, metadata=checkpoint.metadata)
    with pytest.raises(ValueError, match="finite and positive"):
        inspect_nomas_fp8_checkpoint([checkpoint.path])


@pytest.mark.parametrize("direct", [False, True])
def test_bf16_checkpoint_ignores_encoder_but_keeps_decoder_strict(checkpoint, direct):
    """Encoder filtering also applies to ordinary and direct BF16 loads."""
    original = dict(checkpoint.original.state_dict())
    original["encoder.project_in.conv.conv.bias"] = torch.zeros(
        32, dtype=torch.bfloat16
    )
    checkpoint.metadata = {}
    checkpoint.state = original
    model = checkpoint.load(direct)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name], rtol=0, atol=0)
    key = "decoder.layers.0.attn.k_proj.weight"
    weight = checkpoint.state.pop(key)
    with pytest.raises((RuntimeError, ValueError), match="[Mm]issing"):
        checkpoint.load(direct)
    checkpoint.state[key] = weight
    checkpoint.state["decoder.unknown.weight"] = torch.zeros(1, dtype=torch.bfloat16)
    with pytest.raises((RuntimeError, ValueError), match="[Uu]nexpected"):
        checkpoint.load(direct)


def test_rejects_incomplete_manifest(checkpoint):
    """A self-consistent partial manifest must not silently leave BF16 projections."""
    checkpoint.metadata["quantized_source_keys"] = json.dumps(checkpoint.sources[:-1])
    checkpoint.metadata["quantized_layers"] = "4"
    name = checkpoint.sources[-1].removesuffix(".weight")
    del checkpoint.state[name + ".fp8_weight"], checkpoint.state[name + ".fp8_scale"]
    with pytest.raises(ValueError, match="manifest"):
        checkpoint.load()


def test_rejects_missing_decoder_parameters(checkpoint):
    """Ignoring the unused encoder must not weaken decoder completeness checks."""
    del checkpoint.state["decoder.layers.0.attn.k_proj.weight"]
    with pytest.raises(ValueError, match="missing tensors"):
        checkpoint.load()


@pytest.mark.parametrize("block_m", [16, 128])
@pytest.mark.parametrize("tail", [-1, 0, 1])
def test_activation_scale_is_shared_across_token_blocks(block_m, tail):
    """The next token block gets independent scales even for a partial block."""
    tokens = block_m + tail
    x = torch.ones(tokens, 256, dtype=torch.bfloat16)
    x[0, 0] = 224
    x[-1, 128] = 448
    q, scales = _quantize_block_fp8_activation(x, (block_m, 128))
    torch.testing.assert_close(scales[0, 0], torch.tensor(0.5))
    torch.testing.assert_close(q[0, 0].float(), torch.tensor(448.0))
    torch.testing.assert_close(scales[-1, 1], torch.tensor(1.0))
    if tail == 1:
        torch.testing.assert_close(scales[-1, 0], torch.tensor(1 / 448))
        torch.testing.assert_close(q[-1, 0].float(), torch.tensor(448.0))
    else:
        torch.testing.assert_close(scales[:, 0], torch.full((tokens,), 0.5))


@pytest.mark.skipif(not is_nvidia_cuda, reason="requires NVIDIA CUDA")
def test_block_fp8_activation_quantizer_tracks_the_sm90_capability():
    """The fused quantizer follows SM90+, not only the SM103 it was written on."""
    from sglang.kernels.ops import diffusion

    calls = []

    def counted(*args):
        calls.append(args[0].shape)

    x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    for capability, fused in (
        ((8, 9), False),
        ((9, 0), True),
        ((10, 0), True),
        ((10, 3), True),
        ((12, 0), True),
    ):
        calls.clear()
        with (
            patch("torch.cuda.get_device_capability", return_value=capability),
            patch.object(diffusion, "quantize_block_fp8_activation", counted),
        ):
            _quantize_block_fp8_activation(x)
        assert (len(calls) == 1) is fused, capability


@pytest.mark.skipif(
    not is_nvidia_cuda or torch.cuda.get_device_capability() < (9, 0),
    reason="requires the SM90 block activation quantizer",
)
def test_block_fp8_activation_matches_torch_on_partial_strided_blocks():
    values = torch.linspace(-2, 2, 256 * 129, device="cuda").bfloat16().view(256, 129).T
    values[0, 0] = (
        2.03125  # Multiplying by 1/448 and dividing by 448 round differently.
    )
    values[:128, 128:] = 0
    values[-1, 0] = float("nan")
    values[-1, 128] = float("inf")
    quant, scales = _quantize_block_fp8_activation(values)
    # FP32 inputs use the torch path with the same values and scale arithmetic.
    ref_quant, ref_scales = _quantize_block_fp8_activation(values.float())
    assert torch.equal(quant[:128].view(torch.uint8), ref_quant[:128].view(torch.uint8))
    torch.testing.assert_close(
        quant[-1].float(), ref_quant[-1].float(), rtol=0, atol=0, equal_nan=True
    )
    torch.testing.assert_close(scales, ref_scales, rtol=0, atol=0, equal_nan=True)


@pytest.fixture
def int8_layer():
    layer = QuantoInt8Linear(
        130,
        2,
        bias=True,
        params_dtype=torch.bfloat16,
        quant_config=NomasInt8Config({"projection": [2, 130]}),
        prefix="projection",
    )
    with torch.no_grad():
        layer.weight.fill_(127)
        layer.weight_scale.copy_(torch.tensor([[0.01003, 0.02007], [0.03009, 0.04013]]))
        layer.bias.copy_(torch.tensor([0.5, -0.5]))
    return layer


def test_int8_group_boundary_and_partial_final_group(int8_layer):
    inputs = torch.zeros(2, 130, dtype=torch.bfloat16)
    inputs[0, 127] = 1
    inputs[1, 128] = 1
    expected = (127 * int8_layer.weight_scale).bfloat16().T + int8_layer.bias
    torch.testing.assert_close(int8_layer(inputs), expected, rtol=0, atol=0)


def test_int8_loading_rejects_invalid_group_metadata(int8_layer):
    """Reject malformed groupwise scales during weight loading."""
    int8_layer.quant_method.process_weights_after_loading(int8_layer)
    int8_layer.weight_scale = torch.nn.Parameter(
        torch.ones((2, 1), dtype=torch.float32), requires_grad=False
    )
    with pytest.raises(ValueError, match="groupwise shape"):
        int8_layer.quant_method.process_weights_after_loading(int8_layer)


@torch.inference_mode()
def test_int8_dequant_survives_device_moves_and_compile(int8_layer):
    """Fused dequantization supports component offload and compiled inference."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    inputs = torch.ones(2, 130, dtype=torch.bfloat16)
    expected = int8_layer(inputs)
    int8_layer.quant_method.process_weights_after_loading(int8_layer)
    for device in ("cuda", "cpu", "cuda"):
        int8_layer.to(device)
        actual = int8_layer(inputs.to(device)).cpu()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    compiled = torch.compile(int8_layer, fullgraph=True)
    torch.testing.assert_close(compiled(inputs.cuda()).cpu(), expected, rtol=0, atol=0)
    if torch.cuda.device_count() > 1:
        current = torch.cuda.current_device()
        other = (current + 1) % torch.cuda.device_count()
        int8_layer.to(f"cuda:{other}")
        actual = int8_layer(inputs.to(f"cuda:{other}")).cpu()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.cuda.current_device() == current


@pytest.mark.parametrize(
    "cls", [torch.nn.Linear, ColumnParallelLinear, RowParallelLinear]
)
def test_int8_dtype_moves_preserve_scales_and_output(int8_layer, cls):
    model = tiny_model().bfloat16()
    kwargs = {} if cls is torch.nn.Linear else {"params_dtype": torch.bfloat16}
    model.projection = cls(130, 2, bias=True, **kwargs)
    model.camera = torch.nn.Linear(64, 64, dtype=torch.bfloat16)
    camera = model.camera
    configure_nomas_int8(model, NomasInt8Config({"projection": [2, 130]}))
    assert model.camera is camera
    layer = model.projection
    if cls is not torch.nn.Linear:
        assert type(layer) is cls
    with torch.no_grad():
        for name, value in int8_layer.named_parameters():
            getattr(layer, name).copy_(value)
    loader = layer.weight_scale.weight_loader
    inputs = torch.ones(1, 130, dtype=torch.bfloat16)
    expected = int8_layer(inputs)
    for dtype in (torch.bfloat16, torch.float16, torch.bfloat16):
        model.to(device="cpu", dtype=dtype)
        assert layer.weight.dtype == torch.int8
        assert layer.weight_scale.dtype == torch.float32
        assert layer.weight_scale.weight_loader == loader
        torch.testing.assert_close(
            layer.weight_scale, int8_layer.weight_scale, rtol=0, atol=0
        )
    output = layer(inputs)
    torch.testing.assert_close(
        output if cls is torch.nn.Linear else output[0], expected, rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "key,value,error",
    [
        ("group_size", "64", "group_size"),
        ("compute_dtype", "float16", "compute_dtype"),
        ("layers", json.dumps({"projection": [2, 256]}), "shape/dtype mismatch"),
        ("missing_scale", None, "manifest does not match"),
    ],
)
def test_int8_rejects_incompatible_checkpoint(tmp_path, int8_layer, key, value, error):
    metadata = {
        "format": "nomas-int8-bf16-single-v1",
        "group_size": "128",
        "quantization": "symmetric_int8_absmax",
        "compute_dtype": "bfloat16",
        "rounding": "half_away_from_zero",
        "model_type": "HY-Nomas-G/2-32324-MMDiT",
        "layers": json.dumps({"projection": [2, 130]}),
    }
    tensors = {
        "projection.weight_q": int8_layer.weight,
        "projection.weight_scale": int8_layer.weight_scale,
    }
    if key == "missing_scale":
        del tensors["projection.weight_scale"]
    else:
        metadata[key] = value
    path = tmp_path / "weights.safetensors"
    save_file(tensors, path, metadata=metadata)
    with pytest.raises(ValueError, match=error):
        inspect_nomas_int8_checkpoint(path)


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_int8_rejects_invalid_scales(int8_layer, value):
    with torch.no_grad():
        int8_layer.weight_scale[0, 0] = value
    with pytest.raises(ValueError, match="finite and positive"):
        int8_layer.quant_method.process_weights_after_loading(int8_layer)


def test_int8_rejects_non_bf16_input(int8_layer):
    with pytest.raises(TypeError, match="BF16 input"):
        int8_layer(torch.zeros(1, 130))


@pytest.mark.parametrize("cls", [ColumnParallelLinear, RowParallelLinear])
@pytest.mark.parametrize("rank", [0, 1])
def test_parallel_weight_loaders_preserve_group_scales(cls, rank):
    """Row TP shards scales along groups; column TP shards along outputs."""
    weight = (torch.arange(4 * 256).reshape(4, 256) % 255 - 127).to(torch.int8)
    scales = torch.arange(1, 9, dtype=torch.float32).reshape(4, 2) * 0.01003
    full = (
        (weight.float().reshape(4, 2, 128) * scales[..., None])
        .reshape(4, 256)
        .bfloat16()
    )
    inputs = torch.ones(3, 256, dtype=torch.bfloat16)
    kwargs = (
        {"gather_output": False}
        if cls is ColumnParallelLinear
        else {"input_is_parallel": True, "reduce_results": False}
    )
    layer = cls(
        256,
        4,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=NomasInt8Config({"projection": [4, 256]}),
        prefix="projection",
        tp_group=SimpleNamespace(world_size=2, rank_in_group=rank),
        **kwargs,
    )
    layer.weight_loader(layer.weight, weight)
    layer.weight_loader(layer.weight_scale, scales)
    if cls is ColumnParallelLinear:
        x, w = inputs, full[rank * 2 : (rank + 1) * 2]
        expected_scales = scales[rank * 2 : (rank + 1) * 2]
    else:
        x, w = (
            inputs[:, rank * 128 : (rank + 1) * 128],
            full[:, rank * 128 : (rank + 1) * 128],
        )
        expected_scales = scales[:, rank : rank + 1]
    torch.testing.assert_close(layer.weight_scale, expected_scales, rtol=0, atol=0)
    torch.testing.assert_close(
        layer(x)[0], torch.nn.functional.linear(x, w), rtol=0, atol=0
    )


def test_int8_row_parallel_rejects_unaligned_input_shards():
    with pytest.raises(ValueError, match="align to 128"):
        RowParallelLinear(
            130,
            4,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=NomasInt8Config({"projection": [4, 130]}),
            prefix="projection",
            tp_group=SimpleNamespace(world_size=2, rank_in_group=0),
        )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
