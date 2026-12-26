# SPDX-License-Identifier: Apache-2.0
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from diffusers.models.transformers.transformer_cosmos import CosmosRotaryPosEmbed
from transformers import BatchEncoding

from sglang.cli.utils import get_is_diffusion_model
from sglang.multimodal_gen.configs.models.dits.anima import AnimaArchConfig
from sglang.multimodal_gen.configs.pipeline_configs.anima import AnimaPipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.diffusers_generic import (
    DiffusersGenericPipelineConfig,
)
from sglang.multimodal_gen.configs.sample.anima import AnimaSamplingParams
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.registry import get_model_info
from sglang.multimodal_gen.runtime.breakable_cuda_graph.prompt_padding import (
    pad_masked_prompt_kwargs,
)
from sglang.multimodal_gen.runtime.entrypoints.openai import utils as openai_utils
from sglang.multimodal_gen.runtime.loader.weights import hub as hf_diffusers_utils
from sglang.multimodal_gen.runtime.models.dits.anima import AnimaRotaryEmbedding
from sglang.multimodal_gen.runtime.models.encoders.qwen3 import Qwen3Attention
from sglang.multimodal_gen.runtime.models.registry import ModelRegistry
from sglang.multimodal_gen.runtime.pipelines.anima_pipeline import AnimaPipeline
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.anima import (
    AnimaTextConditioningStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.warmup.request_builder import build_warmup_reqs


def test_registry_recognizes_official_and_local_anima(monkeypatch):
    monkeypatch.setattr(
        "sglang.multimodal_gen.registry.maybe_download_model_index",
        lambda _, *, revision=None: {"_class_name": "AnimaModularPipeline"},
    )
    get_model_info.cache_clear()
    for model in ("circlestone-labs/Anima-Base-v1.0-Diffusers", "/models/custom-anima"):
        info = get_model_info(model)
        assert info.pipeline_cls is AnimaPipeline
        assert info.pipeline_config_cls is AnimaPipelineConfig
        assert info.sampling_param_cls is AnimaSamplingParams
    get_model_info.cache_clear()
    assert (
        ModelRegistry.resolve_model_cls("Qwen3Model")[0].__name__ == "Qwen3ForCausalLM"
    )
    assert (
        ModelRegistry.resolve_model_cls("AnimaTextConditioner")[0].__name__
        == "AnimaTextConditioner"
    )


def test_empty_prompt_keeps_a_masked_qwen_token():
    def tokenizer(prompts, **kwargs):
        assert kwargs["padding"] == "longest"
        return BatchEncoding(
            {
                "input_ids": torch.empty(len(prompts), 0, dtype=torch.long),
                "attention_mask": torch.empty(len(prompts), 0, dtype=torch.long),
            }
        )

    inputs = AnimaPipelineConfig().tokenize_prompt([""], tokenizer, {})
    assert inputs.input_ids.shape == (1, 1)
    assert not inputs.attention_mask.any()


def test_breakable_cuda_graph_stays_enabled_for_anima():
    args = SimpleNamespace(
        model_id="circlestone-labs/Anima-Base-v1.0-Diffusers",
        model_path="/models/Anima-Base-v1.0-Diffusers",
        enable_breakable_cuda_graph=True,
        pipeline_config=AnimaPipelineConfig(),
        warmup_resolutions=["512x512"],
    )
    args._is_breakable_cuda_graph_supported_model = lambda: (
        ServerArgs._is_breakable_cuda_graph_supported_model(args)
    )
    ServerArgs._adjust_breakable_cuda_graph_support(args)
    assert args.enable_breakable_cuda_graph


@pytest.mark.parametrize("length", [512, 600])
def test_conditioning_does_not_allow_extra_bcg_padding(length):
    embeds = torch.randn(1, length, 8)
    mask = torch.ones(1, length, dtype=torch.bool)
    batch = SimpleNamespace(
        prompt="landscape",
        negative_prompt="",
        max_sequence_length=1024,
        prompt_embeds=[embeds],
        negative_prompt_embeds=[embeds],
        prompt_attention_mask=[mask],
        negative_attention_mask=[mask],
        prompt_embeds_mask=[mask],
        negative_prompt_embeds_mask=[mask],
        do_classifier_free_guidance=True,
    )
    stage = SimpleNamespace(
        conditioner=None,
        use_declared_component=lambda **kwargs: nullcontext(None),
        _condition=lambda *args: embeds,
    )
    AnimaTextConditioningStage.forward(stage, batch, None)
    for masks in (batch.prompt_embeds_mask, batch.negative_prompt_embeds_mask):
        kwargs = {"encoder_hidden_states": embeds, "encoder_hidden_states_mask": masks}
        assert pad_masked_prompt_kwargs(kwargs, (1024,)) is kwargs
    assert batch.prompt_seq_lens == batch.negative_prompt_seq_lens == [[length]]


def test_qwen_all_masked_row_never_calls_attention_with_empty_kv():
    def attention(*args):
        raise AssertionError("all-masked rows have no valid KV")

    module = SimpleNamespace(attn=attention)
    q = torch.randn(1, 1, 2, 8)
    out = Qwen3Attention._masked_causal_attention(module, q, q, q, (0,))
    torch.testing.assert_close(out, torch.zeros_like(q))


@pytest.mark.parametrize("height,width", [(4, 6), (16, 16), (10, 14)])
def test_rope_matches_cosmos(height, width):
    arch = AnimaArchConfig()
    x = torch.zeros(1, 16, 1, height, width)
    actual = AnimaRotaryEmbedding(arch)(x)
    reference = CosmosRotaryPosEmbed(
        arch.attention_head_dim,
        max_size=arch.max_size,
        patch_size=arch.patch_size,
        rope_scale=arch.rope_scale,
    )(x)
    for a, b in zip(actual, reference):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_latents_and_conditioning_preserve_sample_batch():
    config = AnimaPipelineConfig()
    config.vae_config.post_init()
    batch = SimpleNamespace(
        height=512,
        width=768,
        num_outputs_per_prompt=2,
        prompt_embeds=[torch.randn(2, 512, 8)],
        negative_prompt_embeds=[torch.randn(2, 512, 8)],
        do_classifier_free_guidance=True,
    )
    original = batch.prompt_embeds[0].clone()
    assert config.prepare_latent_shape(batch, 4, 1) == (4, 16, 1, 64, 96)
    assert config.get_latent_dtype(torch.bfloat16) == torch.float32
    config.expand_conditioning_to_sample_batch(batch)
    torch.testing.assert_close(batch.prompt_embeds[0], original.repeat_interleave(2, 0))
    assert batch.negative_prompt_embeds[0].shape == (4, 512, 8)
    latents = torch.randn(4, 16, 1, 64, 96)
    value, sharded = config.shard_latents_for_sp(batch, latents)
    assert value is latents and not sharded


@pytest.mark.parametrize("revision", [None, "v1"])
def test_modular_index_uses_existing_component_loaders(tmp_path, monkeypatch, revision):
    index = {
        "_class_name": "AnimaModularPipeline",
        "_blocks_class_name": "AnimaAutoBlocks",
        "_diffusers_version": "0.39.0.dev0",
        "transformer": [
            "diffusers",
            "CosmosTransformer3DModel",
            {"subfolder": "transformer"},
        ],
        "t5_tokenizer": ["transformers", "T5Tokenizer", {"subfolder": "t5_tokenizer"}],
    }
    path = tmp_path / "modular_model_index.json"
    path.write_text(json.dumps(index))
    assert get_is_diffusion_model(str(tmp_path))
    (tmp_path / "transformer").mkdir()
    (tmp_path / "transformer" / "diffusion_pytorch_model.safetensors").touch()
    (tmp_path / "t5_tokenizer").mkdir()
    config = hf_diffusers_utils.verify_model_config_and_directory(str(tmp_path))
    assert config["transformer"] == index["transformer"][:2]
    assert "_blocks_class_name" not in config
    assert hf_diffusers_utils._verify_diffusers_model_complete(str(tmp_path))
    calls = []

    def download(repo_id, filename, *, revision=None):
        calls.append((filename, revision))
        if filename != "modular_model_index.json":
            raise hf_diffusers_utils.EntryNotFoundError("not found")
        return str(path)

    monkeypatch.setattr(hf_diffusers_utils, "hf_hub_download", download)
    remote = hf_diffusers_utils.maybe_download_model_index(
        "test/anima", revision=revision
    )
    assert remote["transformer"] == config["transformer"]
    assert calls[-2:] == [
        ("model_index.json", revision),
        ("modular_model_index.json", revision),
    ]
    (tmp_path / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "Legacy",
                "_diffusers_version": "0.37.0",
                "transformer": index["transformer"][:2],
            }
        )
    )
    assert (
        hf_diffusers_utils.verify_model_config_and_directory(str(tmp_path))[
            "_class_name"
        ]
        == "Legacy"
    )


def test_modular_index_works_from_offline_cache(tmp_path, monkeypatch):
    path = tmp_path / "modular_model_index.json"
    path.write_text("{}")

    def offline(**kwargs):
        raise hf_diffusers_utils.RequestsConnectionError("offline")

    monkeypatch.setattr(hf_diffusers_utils, "hf_hub_download", offline)
    monkeypatch.setattr(
        "huggingface_hub.try_to_load_from_cache",
        lambda repo_id, filename, *, revision=None: (
            str(path) if filename == "modular_model_index.json" else None
        ),
    )
    assert hf_diffusers_utils._resolve_remote_repo_model_index_path(
        "test/anima"
    ) == str(path)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))


def _size_server_args(pipeline_config):
    return SimpleNamespace(
        model_path="circlestone-labs/Anima-Base-v1.0-Diffusers",
        model_id=None,
        backend="sglang",
        performance_mode="manual",
        pipeline_class_name=None,
        pipeline_config=pipeline_config,
        output_path=None,
        comfyui_mode=True,
        enable_cfg_parallel=False,
        enable_breakable_cuda_graph=False,
        enable_torch_compile=False,
        enable_trace=False,
        attention_backend_config={},
        num_gpus=1,
        warmup_steps=1,
        warmup_num_frames=None,
    )


def _build_image_sampling(server_args, fields):
    with (
        patch.object(openai_utils, "get_global_server_args", return_value=server_args),
        patch.object(
            SamplingParams, "from_pretrained", return_value=AnimaSamplingParams()
        ),
    ):
        return openai_utils.build_sampling_params(
            "size",
            prompt="a cat",
            request_data_type=DataType.IMAGE,
            num_frames=1,
            **fields,
        )


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({"size": "1920x1080"}, (1920, 1072)),
        ({"size": "1000x1000"}, (992, 992)),
        ({"width": 1080, "height": 1920}, (1072, 1920)),
        ({"size": "854x480"}, (848, 480)),
        ({"size": "1024x1024"}, (1024, 1024)),
        ({"size": "1280x720"}, (1280, 720)),
        ({}, (1024, 1024)),
    ],
)
def test_http_size_aligns_to_the_patch_grid(fields, expected):
    config = AnimaPipelineConfig()
    config.vae_config.post_init()
    server_args = _size_server_args(config)
    sampling = _build_image_sampling(server_args, fields)
    assert (sampling.width, sampling.height) == expected
    # the DiT splits the latent into 2x2 patches
    *_, height, width = config.prepare_latent_shape(Req(sampling_params=sampling), 1, 1)
    assert (height % 2, width % 2) == (0, 0)


def test_diffusers_backend_keeps_requested_size():
    server_args = _size_server_args(DiffusersGenericPipelineConfig())
    server_args.backend = "diffusers"
    sampling = _build_image_sampling(server_args, {"size": "1000x1000"})
    assert (sampling.width, sampling.height) == (1000, 1000)


def test_warmup_resolution_aligns_to_the_patch_grid():
    server_args = _size_server_args(AnimaPipelineConfig())
    with patch(
        "sglang.multimodal_gen.runtime.warmup.request_builder.get_model_sampling_defaults",
        return_value=AnimaSamplingParams(),
    ):
        reqs = build_warmup_reqs(
            server_args,
            warmup_resolutions=["1920x1080"],
            warmup_input_path=None,
            server_based_warmup=True,
        )
    assert [(r.width, r.height) for r in reqs] == [(1920, 1072)]


def test_gelu_erf_lookup_accepts_sm100_blackwell(monkeypatch):
    from types import SimpleNamespace

    from sglang.kernels.ops.diffusion.activation import gelu_erf_lookup_triton as mod

    called = {}
    monkeypatch.setattr(
        mod, "current_arch", lambda: SimpleNamespace(is_sm_at_least=lambda m: m <= 10)
    )
    monkeypatch.setattr(mod, "_table", lambda device: torch.empty(1))

    def fake_lookup(x, table):
        called["shape"] = tuple(x.shape)
        return x

    monkeypatch.setattr(mod, "_lookup", fake_lookup)

    class _FakeCudaTensor:
        dtype = torch.bfloat16
        is_cuda = True
        device = torch.device("cuda", 0)
        shape = (1, 4096, 8192)

        def numel(self):
            return 4096 * 8192

        def is_contiguous(self):
            return True

        def is_neg(self):
            return False

    out = mod.try_gelu_erf_lookup(_FakeCudaTensor())
    assert out is not None
    assert called["shape"] == (1, 4096, 8192)

    monkeypatch.setattr(
        mod, "current_arch", lambda: SimpleNamespace(is_sm_at_least=lambda m: m <= 9)
    )
    assert mod.try_gelu_erf_lookup(_FakeCudaTensor()) is None


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="Requires Blackwell SM100+ CUDA GPU",
)
def test_anima_sm100_bitexact_fusions_and_cross_block_resnorm():
    from sglang.kernels.ops.diffusion.activation.gelu_erf_lookup_triton import (
        try_gelu_erf_lookup,
    )
    from sglang.multimodal_gen.runtime.models.dits.anima import (
        AnimaAdaLayerNorm,
        _residual_then_norm,
    )

    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.manual_seed(0)

    # 1. Bit-exact GELU erf lookup on SM100+
    x_gelu = torch.randn(1, 4096, 8192, device=device, dtype=dtype)
    out_lut = try_gelu_erf_lookup(x_gelu)
    assert out_lut is not None
    ref_gelu = torch.nn.functional.gelu(x_gelu)
    assert torch.equal(out_lut.view(torch.int16), ref_gelu.view(torch.int16))

    # 2. Bit-exact gated resnorm for both gated block norm and ungated norm_out
    with torch.no_grad():
        res = torch.randn(1, 256, 2048, device=device, dtype=dtype)
        upd = torch.randn(1, 256, 2048, device=device, dtype=dtype)
        gate = torch.randn(1, 1, 2048, device=device, dtype=dtype)
        et = torch.randn(1, 2048, device=device, dtype=dtype)
        temb = torch.randn(1, 6144, device=device, dtype=dtype)
        silu_et = torch.nn.functional.silu(et)

        for gated in (True, False):
            norm = AnimaAdaLayerNorm(2048, 256, gated=gated).to(
                device=device, dtype=dtype
            )
            norm.linear_1.weight.data.normal_(0, 0.02)
            norm.linear_2.weight.data.normal_(0, 0.02)
            norm.eval()
            ref_res = res + gate * upd
            ref_out = norm(ref_res, et, temb)
            fus_x, fus_res, fus_gate = _residual_then_norm(
                norm,
                res,
                upd,
                gate,
                et,
                temb,
                None,
                silu_embedded_timestep=silu_et,
            )
            assert torch.equal(fus_res, ref_res)
            if gated:
                assert torch.equal(fus_x, ref_out[0])
                assert torch.equal(fus_gate, ref_out[1])
            else:
                assert torch.equal(fus_x, ref_out)
                assert fus_gate is None
