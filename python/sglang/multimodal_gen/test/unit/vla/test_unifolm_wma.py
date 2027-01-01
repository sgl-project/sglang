# SPDX-License-Identifier: Apache-2.0
"""UnifoLM-WMA-0: networks, sampler and checkpoint names, and requests to the endpoint."""

import base64
import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
import transformers
from diffusers import DDIMScheduler
from diffusers.models.resnet import TemporalConvLayer
from diffusers.models.transformers.transformer_temporal import (
    TransformerTemporalModel,
)
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from safetensors.torch import save_file
from torch import Tensor, nn

from sglang.multimodal_gen.configs.pipeline_configs.unifolm_wma import (
    NORMALIZED_ROBOT,
    UnifoLMWMAArch,
    UnifoLMWMAPipelineConfig,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.entrypoints.action import api as action_api
from sglang.multimodal_gen.runtime.entrypoints.scheduler_client import (
    async_scheduler_client,
)
from sglang.multimodal_gen.runtime.managers.memory_managers import component_manager
from sglang.multimodal_gen.runtime.models.vlas.unifolm_wma_policy import (
    UnifoLMWMAPolicyModel,
    split_checkpoint,
)
from sglang.multimodal_gen.runtime.models.vlas.unifolm_wma_unet import (
    TemporalConv,
    TemporalTransformer,
)
from sglang.multimodal_gen.runtime.pipelines.unifolm_wma import UnifoLMWMAPipeline
from sglang.multimodal_gen.runtime.pipelines_core.executors.sync_executor import (
    SyncExecutor,
)
from sglang.multimodal_gen.runtime.vla.unifolm_wma import sampler
from sglang.multimodal_gen.runtime.vla.unifolm_wma.processor import UnifoLMWMAInputs
from sglang.multimodal_gen.runtime.vla.unifolm_wma.sampler import VideoSchedule
from sglang.srt.runtime_context import get_parallel

SMALL = UnifoLMWMAArch(
    model_channels=32,
    head_dim=16,
    init_attn_heads=2,
    context_dim=32,
    latent_size=(8, 16),
    head_down_dims=(16, 32, 64, 128),
    clip_vision_dim=32,
    resampler_depth=1,
    resampler_heads=2,
    action_projector_heads=2,
    vae_channels=(32, 32, 32, 32),
)


_MODEL_PATH = "unitreerobotics/UnifoLM-WMA-0-Dual"
_ARM_STATS = {
    "observation.state/min": torch.tensor([-1.0, 0.0, 10.0]),
    "observation.state/max": torch.tensor([1.0, 4.0, 30.0]),
    "action/min": torch.tensor([100.0, -8.0]),
    "action/max": torch.tensor([300.0, -2.0]),
}
_ARM_STATE = [[0.5, 1.0, 15.0], [0.0, 2.0, 20.0]]
_ARM_STATE_NORMALIZED = [[0.5, -0.5, -0.5], [0.0, 0.0, 0.0]]


@pytest.fixture(scope="module", autouse=True)
def parallel_context():
    """What a server sets before it builds the model; sglang's CLIP layers read it."""
    with get_parallel().override(
        tp_size=1, tp_rank=0, tp_group=None, attn_tp_size=1, attn_tp_rank=0
    ):
        yield


def _small_model() -> UnifoLMWMAPolicyModel:
    torch.manual_seed(0)
    model = UnifoLMWMAPolicyModel(SMALL).eval()
    # sglang's linear layers start with uninitialized memory.
    for encoder in (model.text_encoder, model.image_encoder):
        for parameter in encoder.parameters():
            nn.init.normal_(parameter, std=0.02)
    return model


def _inputs() -> UnifoLMWMAInputs:
    generator = torch.Generator().manual_seed(1)
    height, width = (8 * size for size in SMALL.latent_size)
    return UnifoLMWMAInputs(
        frames=torch.rand(2, 3, height, width, generator=generator) * 2 - 1,
        clip_pixels=torch.randn(1, 3, 224, 224, generator=generator),
        token_ids=torch.randint(0, 49408, (1, 77), generator=generator),
        state=torch.rand(1, 2, 16, generator=generator) * 2 - 1,
        robot=NORMALIZED_ROBOT,
        fps=15,
    )


@pytest.mark.parametrize("num_inference_steps", [20, 50])
def test_video_step_matches_diffusers_without_rescale(num_inference_steps):
    reference = DDIMScheduler(
        beta_schedule="scaled_linear",
        beta_start=0.00085,
        beta_end=0.012,
        prediction_type="v_prediction",
        rescale_betas_zero_snr=True,
        timestep_spacing="trailing",
        clip_sample=False,
        set_alpha_to_one=False,
    )
    reference.set_timesteps(num_inference_steps)
    with patch.object(sampler, "_RESCALE_END", 1.0):
        schedule = VideoSchedule(num_inference_steps=num_inference_steps)
    assert schedule.timesteps == tuple(reference.timesteps.tolist())
    generator = torch.Generator().manual_seed(0)
    for index, timestep in enumerate(schedule.timesteps):
        sample, velocity, noise = torch.randn(3, 64, generator=generator)
        if index == 0:
            # Zero signal, so x0 is -velocity and all the rest is fresh noise. diffusers
            # adds the root of a rounding error here, up to 2.5e-4 or NaN by the CPU.
            alpha_prev = reference.alphas_cumprod[schedule.timesteps[1]]
            expected = (1 - alpha_prev).sqrt() * noise - alpha_prev.sqrt() * velocity
            tolerance = 1e-3
        else:
            expected = reference.step(
                velocity, timestep, sample, eta=1.0, variance_noise=noise
            ).prev_sample
            tolerance = 1e-4
        actual = schedule.step(
            index=index, sample=sample, velocity=velocity, noise=noise
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=tolerance)


@torch.no_grad()
def test_temporal_conv_matches_diffusers():
    torch.manual_seed(0)
    reference = TemporalConvLayer(in_dim=32)
    # diffusers zero-initialises the last convolution, which would hide the others.
    nn.init.normal_(reference.conv4[-1].weight, std=0.1)
    layer = TemporalConv(channels=32, num_frames=4)
    layer.load_state_dict(reference.state_dict())
    hidden_states = torch.randn(2 * 4, 32, 3, 5)

    expected = reference(hidden_states, num_frames=4)

    torch.testing.assert_close(layer(hidden_states), expected, rtol=0, atol=1e-6)


@torch.no_grad()
def test_temporal_transformer_matches_diffusers():
    torch.manual_seed(0)
    reference = TransformerTemporalModel(
        num_attention_heads=2,
        attention_head_dim=16,
        in_channels=32,
        norm_num_groups=32,
        activation_fn="geglu",
        double_self_attention=True,
    )
    layer = TemporalTransformer(
        channels=32, num_heads=2, head_dim=16, num_frames=4, conv_projection=False
    )
    layer.load_state_dict(reference.state_dict())
    # Small values, so that the GroupNorm eps matters too.
    hidden_states = 0.01 * torch.randn(2 * 4, 32, 3, 5)

    expected = reference(hidden_states, num_frames=4).sample

    torch.testing.assert_close(layer(hidden_states), expected)


def _open_clip_layers(encoder: nn.Module) -> dict[str, Tensor]:
    state_dict = {}
    for index, layer in enumerate(encoder.layers):
        block = f"transformer.resblocks.{index}."
        attention = layer.self_attn
        parts = {
            "ln_1": layer.layer_norm1,
            "ln_2": layer.layer_norm2,
            "attn.out_proj": attention.out_proj,
            "mlp.c_fc": layer.mlp.fc1,
            "mlp.c_proj": layer.mlp.fc2,
        }
        for kind in ("weight", "bias"):
            for name, part in parts.items():
                state_dict[f"{block}{name}.{kind}"] = part.get_parameter(kind)
            # The order inside torch.nn.MultiheadAttention's joint projection.
            joint = (attention.q_proj, attention.k_proj, attention.v_proj)
            state_dict[f"{block}attn.in_proj_{kind}"] = torch.cat(
                [part.get_parameter(kind) for part in joint]
            )
    return state_dict


@torch.no_grad()
def test_clip_encoders_match_transformers():
    """Checkpoint names, layer counts and the layer each output is taken from."""
    sizes = {
        "hidden_size": 32,
        "intermediate_size": 128,
        "num_attention_heads": 16,
        "hidden_act": "gelu",
    }
    text = transformers.CLIPTextModel(
        transformers.CLIPTextConfig(num_hidden_layers=24, **sizes)
    ).eval()
    image = transformers.CLIPVisionModel(
        transformers.CLIPVisionConfig(num_hidden_layers=32, patch_size=14, **sizes)
    ).eval()
    text_tensors = {
        "token_embedding.weight": text.embeddings.token_embedding.weight,
        "positional_embedding": text.embeddings.position_embedding.weight,
        "ln_final.weight": text.final_layer_norm.weight,
        "ln_final.bias": text.final_layer_norm.bias,
        **_open_clip_layers(text.encoder),
    }
    image_tensors = {
        "class_embedding": image.embeddings.class_embedding,
        "positional_embedding": image.embeddings.position_embedding.weight,
        "conv1.weight": image.embeddings.patch_embedding.weight,
        "ln_pre.weight": image.pre_layrnorm.weight,
        "ln_pre.bias": image.pre_layrnorm.bias,
        **_open_clip_layers(image.encoder),
    }
    components = split_checkpoint(
        {f"cond_stage_model.model.{name}": text_tensors[name] for name in text_tensors}
        | {
            f"embedder.model.visual.{name}": image_tensors[name]
            for name in image_tensors
        }
    )
    model = _small_model()
    model.text_encoder.load_state_dict(components["text_encoder"], strict=True)
    model.image_encoder.load_state_dict(components["image_encoder"], strict=True)
    inputs = _inputs()

    text_layers = text(inputs.token_ids, output_hidden_states=True).hidden_states
    image_layers = image(inputs.clip_pixels, output_hidden_states=True).hidden_states
    expected_text = text.final_layer_norm(text_layers[-2])
    actual_text = model.text_encoder(inputs.token_ids).last_hidden_state
    actual_image = model.image_encoder(inputs.clip_pixels).last_hidden_state

    torch.testing.assert_close(actual_text, expected_text, rtol=0, atol=1e-5)
    torch.testing.assert_close(actual_image, image_layers[-1], rtol=0, atol=1e-5)


def test_checkpoint_with_python_objects_is_refused(tmp_path: Path):
    """Unpickling an object runs code that whoever wrote the file chose."""
    path = tmp_path / "model.ckpt"
    torch.save({"state_dict": {}, "optimizer": Path}, path)

    with pytest.raises(ValueError, match="plain tensors"):
        UnifoLMWMAPolicyModel.from_pretrained(
            checkpoint_path=path,
            config=UnifoLMWMAPipelineConfig(),
            device=torch.device("cpu"),
        )


@pytest.fixture(scope="module")
def policy_model():
    return _small_model()


def _frames(*, height: int = 48, width: int = 64) -> list[dict[str, str]]:
    shape = (2, height, width, 3)
    encoded = []
    for image in np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8):
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="PNG", compress_level=1)
        encoded.append({"b64_json": base64.b64encode(buffer.getvalue()).decode()})
    return encoded


@pytest.fixture
def stats_dir(tmp_path: Path) -> str:
    for robot, scale in (("arm", 1), ("leg", 2)):
        folder = tmp_path / "transitions" / robot / "meta_data"
        folder.mkdir(parents=True)
        stats = {name: scale * _ARM_STATS[name] for name in _ARM_STATS}
        save_file(stats, folder / "stats.safetensors")
    return str(tmp_path / "transitions")


@pytest.fixture
def serve(policy_model, tmp_path: Path, monkeypatch):
    """Client of a server whose worker runs in this process."""
    monkeypatch.setattr(component_manager, "_GLOBAL_COMPONENT_RESIDENCY_MANAGER", None)
    vocab = {"!": 0, "a</w>": 1, "<|startoftext|>": 2, "<|endoftext|>": 3}
    transformers.CLIPTokenizer(vocab=vocab, merges=[]).save_pretrained(
        tmp_path / "tokenizer"
    )

    def start(action_stats_dir: str | None = None) -> TestClient:
        config = UnifoLMWMAPipelineConfig(
            arch=SMALL, image_size=(64, 128), action_stats_dir=action_stats_dir
        )
        server_args = SimpleNamespace(
            model_path=_MODEL_PATH,
            served_model_name="wma",
            model_id=None,
            revision=None,
            component_paths={"tokenizer": str(tmp_path / "tokenizer")},
            warmup_mode="off",
            disagg_role=RoleType.MONOLITHIC,
            tp_size=1,
            sp_degree=1,
            output_path=None,
            comfyui_mode=False,
            enable_trace=False,
            attention_backend_config=None,
            disable_conditioning_cache=True,
            use_fsdp_inference=False,
            enable_layerwise_nvtx_marker=False,
            stage_deployment=None,
            pipeline_config=config,
        )
        config.validate_server_args(server_args)
        pipeline = UnifoLMWMAPipeline(
            _MODEL_PATH,
            server_args,
            loaded_modules={"policy_model": policy_model},
            executor=SyncExecutor(server_args=server_args),
        )

        async def forward(request):
            return pipeline.forward(request, server_args)

        monkeypatch.setattr(async_scheduler_client, "forward", forward)
        app = FastAPI()
        app.include_router(action_api.router)
        app.state.server_args = server_args
        return TestClient(app)

    return start


def _request(
    observation: dict[str, Any], *, robot: str | None = "arm", **parameters: Any
) -> dict[str, Any]:
    return {
        "input": {"task": "a", "embodiment_tag": robot, "observation": observation},
        "parameters": {"num_inference_steps": 2, "seed": 7, **parameters},
    }


def _generate(client: TestClient, payload: dict[str, Any]) -> dict[str, Any]:
    response = client.post("/v1/actions/generations", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


def _values(body: dict[str, Any]) -> np.ndarray:
    return np.asarray(body["data"][0]["action"]["values"])


def test_robot_units_are_the_scaled_model_units(serve, stats_dir):
    video = {"top": _frames()}
    body = _generate(serve(stats_dir), _request({"video": video, "state": _ARM_STATE}))
    padded_state = np.pad(_ARM_STATE_NORMALIZED, ((0, 0), (0, 13))).tolist()
    normalized = _generate(
        serve(),
        _request({"video": video, "state": padded_state}, robot="normalized"),
    )

    actions = (_values(normalized)[:, :2] + 1) / 2 * [200.0, 6.0] + [100.0, -8.0]
    states = np.asarray(normalized["extras"]["states"])[:, :3]
    states = (states + 1) / 2 * [2.0, 4.0, 20.0] + [-1.0, 0.0, 10.0]
    np.testing.assert_allclose(_values(body), actions, atol=1e-4)
    np.testing.assert_allclose(body["extras"]["states"], states, atol=1e-4)


def test_normalized_actions_are_never_returned_unasked(serve):
    """A client that expects robot units would move the robot with [-1, 1] values."""
    observation = {"video": {"top": _frames()}, "state": [[0.0] * 16] * 2}

    response = serve().post(
        "/v1/actions/generations", json=_request(observation, robot=None)
    )

    assert response.status_code == 400
    assert "action_stats_dir" in response.json()["detail"]


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("embodiment", "leg", "unknown names in input.observation: ['embodiment']"),
        ("state", [[3e38] * 3] * 2, "finite numbers up to"),
        ("video", {"top": _frames(height=3000, width=4000)}, "pixels"),
    ],
)
def test_unusable_input_is_a_client_error(serve, stats_dir, field, value, message):
    observation = {"video": {"top": _frames()}, "state": _ARM_STATE, field: value}

    response = serve(stats_dir).post(
        "/v1/actions/generations", json=_request(observation)
    )

    assert response.status_code == 400
    assert message in response.json()["detail"]
