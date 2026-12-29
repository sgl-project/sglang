# SPDX-License-Identifier: Apache-2.0
"""Core unit tests for FLUX.3 Image Klein RL rollout glue.

Only tests FLUX.3-specific contracts (shared FlowRolloutController / rollout_hooks
semantics are covered by test_scheduler_rollout_unit.py and test_rollout_hooks.py):

1. test_ode_rollout_matches_serving_bit_for_bit ......... Python-float ODE parity + timesteps*1000
2. test_multi_output_sde_rollout_seeds_env_and_decode ... N=2 reshape, CPU seed independence,
                                                          2x-CFG view clone, L_txt=1/N env, DecodeStage
3. test_stop_step_cuts_schedule_and_lands_on_x0 ......... stop_step_index cuts schedule, keeps sigma_max
4. test_cfg_off_transition_seam ......................... denoise_packed(transition=...) kwarg contract
5. test_rollout_admission_and_grouped_request_guards .... i2i/flow_map/grouped rejection + serving safety
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.configs.pipeline_configs.flux3_image import (
    Flux3ImagePipelineConfig,
    Flux3ImageSamplingParams,
)
from sglang.multimodal_gen.configs.post_training.rl_rollout import PRIMARY_STREAM
from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import (
    _build_response,
)
from sglang.multimodal_gen.runtime.managers.gpu_worker import _skip_decode_error
from sglang.multimodal_gen.runtime.models.dits.flux3_image import TEXT
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import (
    SKIP_DECODE_UNSUPPORTED_ERROR,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages import (
    flux3_image as flux3_image_stage_module,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.flux3_image import (
    Flux3ImageDecodeStage,
    Flux3ImageDenoiseStage,
    Flux3ImageTextEncodeStage,
    build_timesteps,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.flux3_image_rollout import (
    _derive_rollout_seed,
)


class _FakeFlux3DiT(torch.nn.Module):
    """Deterministic toy DiT whose velocity depends on latent state, text, and timestep."""

    def __init__(self, *, out_dtype: torch.dtype = torch.float32):
        super().__init__()
        self.out_dtype = out_dtype

    def rope(self, ids: torch.Tensor) -> torch.Tensor:
        return ids

    def can_reuse_mode_blocks(self) -> bool:
        return False

    def forward(self, *, packed) -> dict[str, torch.Tensor]:
        image = packed.data["image"]
        text = packed.data[TEXT]
        timestep = packed.timesteps["image"]
        chunks = []
        for idx in range(packed.num_samples):
            img_start, img_end = packed.mode_indices["image"][idx]
            txt_start, txt_end = packed.mode_indices[TEXT][idx]
            step_timestep = (
                timestep[0] if timestep.shape[0] == 1 else timestep[img_start]
            )
            txt_bias = text[txt_start:txt_end].mean(dim=0).mean()
            vel = (
                -0.35 * image[img_start:img_end] + 0.1 * txt_bias + 0.25 * step_timestep
            )
            chunks.append(vel.to(dtype=self.out_dtype))
        return {"image": torch.cat(chunks, dim=0)}


class _FakeFlux3VAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def decode(self, latents):
        return torch.zeros(latents.shape[0], 3, 32, 32)


def _make_package_config(*, flow_map: bool = False, steps: int = 4, alpha: float = 3.0):
    return SimpleNamespace(
        dit=SimpleNamespace(
            flow_map=flow_map,
            in_channels={"image": 4, "image_cond": 4, TEXT: 3},
            image_rope_scale=0.5,
        ),
        sampler=SimpleNamespace(steps=steps, alpha=alpha, guidance=3.5, size=(32, 32)),
        vae=SimpleNamespace(dtype="fp32"),
    )


def _make_server_args(package_config):
    pipeline_config = Flux3ImagePipelineConfig(flux3_alpha=package_config.sampler.alpha)
    pipeline_config.flux3_package = SimpleNamespace(config=package_config)
    return SimpleNamespace(
        pipeline_config=pipeline_config,
        enable_cfg_parallel=False,
        enable_breakable_cuda_graph=False,
        enable_torch_compile=False,
        enable_attention_backend_autotune=False,
        dit_layerwise_offload=False,
        disagg_role=None,
        component_precisions={},
        output_path=None,
        comfyui_mode=False,
        enable_layerwise_nvtx_marker=False,
    )


def _make_stage(dit, package_config, server_args) -> Flux3ImageDenoiseStage:
    stage = Flux3ImageDenoiseStage(transformer=dit, package_config=package_config)
    stage.server_args = server_args
    stage._maybe_enable_cache_dit_and_torch_compile = lambda *_args, **_kwargs: None
    return stage


def _make_request(
    *,
    rollout: bool,
    steps: int = 4,
    guidance_scale: float = 3.5,
    seed: int = 17,
    neg_text_len: int = 3,
    pos_text_len: int = 5,
    **rollout_kwargs,
) -> Req:
    params = Flux3ImageSamplingParams(
        prompt="a red fox",
        negative_prompt="",
        width=32,
        height=32,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        seed=seed,
        generator_device="cpu",
        rollout=rollout,
        **rollout_kwargs,
    )
    req = Req(sampling_params=params)
    neg_tokens = torch.linspace(-0.5, 0.2, neg_text_len * 3).reshape(neg_text_len, 3)
    pos_tokens = torch.linspace(0.3, 1.1, pos_text_len * 3).reshape(pos_text_len, 3)
    neg_ids = torch.arange(neg_text_len * 4, dtype=torch.float32).reshape(
        neg_text_len, 4
    )
    pos_ids = (
        torch.arange(pos_text_len * 4, dtype=torch.float32).reshape(pos_text_len, 4)
        + 10.0
    )
    req.extra["flux3_text"] = [(neg_tokens, neg_ids), (pos_tokens, pos_ids)]
    req.extra["flux3_condition"] = None
    req.extra["flux3_crop"] = None
    return req


@pytest.fixture
def cpu_stage_env(monkeypatch):
    monkeypatch.setattr(
        flux3_image_stage_module,
        "get_local_torch_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(
        flux3_image_stage_module,
        "resolve_sequential_cfg",
        lambda *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.post_training.sp_utils.get_sp_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        "sglang.multimodal_gen.configs.pipeline_configs.base.get_sp_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        "sglang.multimodal_gen.configs.pipeline_configs.base.get_sp_parallel_rank",
        lambda: 0,
    )


def test_ode_rollout_matches_serving_bit_for_bit(cpu_stage_env):
    """`_serving_ode_transition` matches `denoise_packed` bit-for-bit (including
    bf16 velocities) and records `timesteps = sigmas * 1000` for miles replay."""
    package = _make_package_config(steps=4, alpha=3.0)
    server_args = _make_server_args(package)

    serving_req = _make_request(rollout=False, steps=4)
    _make_stage(_FakeFlux3DiT(out_dtype=torch.bfloat16), package, server_args).forward(
        serving_req, server_args
    )

    rollout_req = _make_request(
        rollout=True,
        steps=4,
        rollout_sde_type="ode",
        rollout_noise_level=0.0,
        rollout_log_prob_no_const=True,
        rollout_return_dit_trajectory=True,
    )
    _make_stage(_FakeFlux3DiT(out_dtype=torch.bfloat16), package, server_args).forward(
        rollout_req, server_args
    )

    assert torch.equal(rollout_req.latents, serving_req.latents)
    stream = rollout_req.rollout_trajectory_data.streams[PRIMARY_STREAM]
    trajectory = stream.dit_trajectory
    assert trajectory.latents.shape == (1, 5, 4, 4)
    assert torch.equal(trajectory.latents[0, -1], rollout_req.latents)
    expected_sigmas = build_timesteps(4, 3.0)
    assert torch.equal(trajectory.sigmas, expected_sigmas)
    torch.testing.assert_close(
        trajectory.timesteps / 1000.0, expected_sigmas, rtol=0, atol=0
    )


def test_multi_output_sde_rollout_seeds_env_and_decode(cpu_stage_env):
    """Verifies `num_outputs_per_prompt=2` packed reshaping, independent CPU SDE
    seeds (no collision with `noise_tokens`), 2x-CFG view cloning, `denoising_env`
    slicing under `L_txt=1` and `L_txt=N`, and `Flux3ImageDecodeStage` forwarding."""
    package = _make_package_config(steps=3, alpha=3.0)
    server_args = _make_server_args(package)

    # Multi-output ODE matches serving bit-for-bit.
    serving_req = _make_request(
        rollout=False, steps=3, seed=23, num_outputs_per_prompt=2
    )
    _make_stage(_FakeFlux3DiT(), package, server_args).forward(serving_req, server_args)
    ode_req = _make_request(
        rollout=True,
        steps=3,
        seed=23,
        num_outputs_per_prompt=2,
        rollout_sde_type="ode",
        rollout_noise_level=0.0,
        rollout_log_prob_no_const=True,
        rollout_return_dit_trajectory=True,
    )
    _make_stage(_FakeFlux3DiT(), package, server_args).forward(ode_req, server_args)
    assert torch.equal(ode_req.latents, serving_req.latents)

    # Multi-output SDE with L_txt == N (neg=2) and L_txt == 1 (pos=1).
    sde_req = _make_request(
        rollout=True,
        steps=3,
        seed=23,
        neg_text_len=2,
        pos_text_len=1,
        num_outputs_per_prompt=2,
        rollout_sde_type="sde",
        rollout_noise_level=0.7,
        rollout_debug_mode=True,
        rollout_return_dit_trajectory=True,
        rollout_return_denoising_env=True,
    )
    _make_stage(_FakeFlux3DiT(), package, server_args).forward(sde_req, server_args)

    stream = sde_req.rollout_trajectory_data.streams[PRIMARY_STREAM]
    latents = stream.dit_trajectory.latents
    assert latents.shape == (2, 4, 4, 4)
    assert stream.rollout_log_probs.shape == (2, 3)
    assert (
        latents.untyped_storage().nbytes() == latents.numel() * latents.element_size()
    )

    # Each sample draws SDE variance noise from its own salted seed (not noise_tokens's).
    noises = stream.rollout_debug_tensors.rollout_variance_noises
    assert not torch.equal(noises[0, 0], noises[1, 0])
    for idx in range(2):
        expected_noise = torch.randn(
            (4, 4),
            generator=torch.Generator(device="cpu").manual_seed(
                _derive_rollout_seed(23 + idx)
            ),
        )
        assert torch.equal(noises[idx, 0], expected_noise)
        assert not torch.equal(noises[idx, 0], latents[idx, 0])

    # DecodeStage forwards trajectory data and rollout_api slices per sample cleanly.
    decode_stage = Flux3ImageDecodeStage(_FakeFlux3VAE(), package)
    decode_stage.server_args = server_args
    output_batch = decode_stage.forward(sde_req, server_args)
    assert output_batch.rollout_trajectory_data is sde_req.rollout_trajectory_data

    responses = _build_response(
        request_id="req-multi",
        prompt="a red fox",
        seed=23,
        rollout=True,
        result=output_batch,
        num_outputs=2,
    )
    assert len(responses) == 2
    for resp in responses:
        assert resp.dit_trajectory["latents"]["shape"] == [4, 4, 4]
        assert resp.rollout_log_probs["shape"] == [3]
        assert resp.denoising_env["pos_cond_kwargs"]["encoder_hidden_states"][
            "shape"
        ] == [1, 3]
        assert resp.denoising_env["neg_cond_kwargs"]["encoder_hidden_states"][
            "shape"
        ] == [2, 3]
        assert resp.denoising_env["pos_cond_kwargs"]["flux3_img_4d_rope_pos_ids"][
            "shape"
        ] == [4, 4]

    stored: dict[str, torch.Tensor] = {}
    store_responses = _build_response(
        request_id="req-multi-store",
        prompt="a red fox",
        seed=23,
        rollout=True,
        result=output_batch,
        stored=stored,
        num_outputs=2,
    )
    assert len(store_responses) == 2
    for resp in store_responses:
        pos_key = resp.denoising_env["pos_cond_kwargs"]["encoder_hidden_states"][
            "__store__"
        ]
        neg_key = resp.denoising_env["neg_cond_kwargs"]["encoder_hidden_states"][
            "__store__"
        ]
        assert stored[pos_key].shape == (1, 3)
        assert stored[neg_key].shape == (2, 3)


@pytest.mark.parametrize("stop_step_index", [0, 1])
def test_stop_step_cuts_schedule_and_lands_on_x0(cpu_stage_env, stop_step_index):
    """`rollout_stop_step_index` truncates the stepping schedule while keeping the
    uncut `sigma_max` in `FlowRolloutController`."""
    package = _make_package_config(steps=4, alpha=3.0)
    server_args = _make_server_args(package)
    noise_level = 0.7
    req = _make_request(
        rollout=True,
        steps=4,
        rollout_sde_type="sde",
        rollout_noise_level=noise_level,
        rollout_debug_mode=True,
        rollout_return_dit_trajectory=True,
        rollout_stop_step_index=stop_step_index,
    )
    _make_stage(_FakeFlux3DiT(), package, server_args).forward(req, server_args)

    stream = req.rollout_trajectory_data.streams[PRIMARY_STREAM]
    trajectory = stream.dit_trajectory
    full_schedule = build_timesteps(4, 3.0)
    expected_sigmas = [full_schedule[i].item() for i in range(stop_step_index + 1)] + [
        0.0
    ]
    assert trajectory.latents.shape == (1, stop_step_index + 2, 4, 4)
    assert trajectory.sigmas.tolist() == pytest.approx(expected_sigmas)
    assert torch.equal(trajectory.latents[0, -1], req.latents)
    assert torch.isfinite(stream.rollout_log_probs).all()
    # Step 0 has current_sigma == 1.0 and uses uncut sigma_max == full_schedule[1].
    uncut_sigma_max = full_schedule[1].item()
    expected_step0_std = (
        math.sqrt(1.0 / (1.0 - uncut_sigma_max))
        * noise_level
        * math.sqrt(1.0 - expected_sigmas[1])
    )
    assert stream.rollout_debug_tensors.rollout_noise_std_devs[
        0, 0
    ].item() == pytest.approx(expected_step0_std, rel=1e-5)


@pytest.mark.parametrize("return_denoising_env", [True, False])
def test_zero_step_rollout_short_circuits_flux3_before_dit(
    cpu_stage_env, return_denoising_env
):
    """stop_step_index=-1 exits Flux3ImageDenoiseStage via rollout_hooks before
    acquiring or calling the DiT (including its rope module)."""
    package = _make_package_config(steps=4, alpha=3.0)
    server_args = _make_server_args(package)
    req = _make_request(
        rollout=True,
        steps=4,
        rollout_sde_type="sde",
        rollout_noise_level=0.7,
        rollout_return_denoising_env=return_denoising_env,
        rollout_return_dit_trajectory=True,
        rollout_return_generated_output=False,
        rollout_stop_step_index=-1,
    )

    class _ExplodingDiT(torch.nn.Module):
        def rope(self, *args, **kwargs):
            raise AssertionError("DiT rope must not run on rollout_stop_step_index=-1")

        def forward(self, *args, **kwargs):
            raise AssertionError("DiT must not run on rollout_stop_step_index=-1")

    stage = _make_stage(_ExplodingDiT(), package, server_args)
    stage.server_args = server_args
    stage(req, server_args)

    data = req.rollout_trajectory_data
    assert data is not None
    assert (data.denoising_env is not None) is return_denoising_env
    full_schedule = build_timesteps(4, 3.0)
    traj = data.streams[PRIMARY_STREAM].dit_trajectory
    assert traj.latents.shape == (1, 1, 4, 4)
    assert traj.sigmas.tolist() == pytest.approx([full_schedule[0].item()])
    assert traj.uncut_sigmas.tolist() == pytest.approx(full_schedule.tolist())
    assert traj.uncut_timesteps.tolist() == pytest.approx(
        (full_schedule[:-1] * 1000.0).tolist()
    )


def test_zero_step_rollout_grouped_requests_flux3(cpu_stage_env):
    """Grouped FLUX.3 0-step rollout requests route through PipelineStage.__call__
    so ZeroStepRolloutComplete is caught instead of escaping."""
    package = _make_package_config(steps=4, alpha=3.0)
    server_args = _make_server_args(package)
    reqs = [
        _make_request(
            rollout=True,
            steps=4,
            seed=seed,
            rollout_sde_type="sde",
            rollout_noise_level=0.7,
            rollout_return_denoising_env=True,
            rollout_return_dit_trajectory=True,
            rollout_return_generated_output=False,
            rollout_stop_step_index=-1,
        )
        for seed in (11, 12)
    ]

    class _ExplodingDiT(torch.nn.Module):
        def rope(self, *args, **kwargs):
            raise AssertionError("DiT rope must not run on rollout_stop_step_index=-1")

        def forward(self, *args, **kwargs):
            raise AssertionError("DiT must not run on rollout_stop_step_index=-1")

    stage = _make_stage(_ExplodingDiT(), package, server_args)
    stage.server_args = server_args
    results = stage.run_grouped_requests(reqs, server_args)
    assert len(results) == 2
    for res in results:
        assert res.rollout_trajectory_data is not None
        assert res.rollout_trajectory_data.denoising_env is not None
        traj = res.rollout_trajectory_data.streams[PRIMARY_STREAM].dit_trajectory
        assert traj.uncut_sigmas is not None and len(traj.uncut_sigmas) == 5


def test_cfg_off_transition_seam(cpu_stage_env, monkeypatch):
    """Locks the `denoise_packed(..., transition=...)` kwarg contract consumed by
    miles_diffusion's `patch_flux3_image_cfg_off.py` when guidance <= 1.0."""
    package = _make_package_config(steps=3, alpha=3.0)
    server_args = _make_server_args(package)
    original_denoise_packed = flux3_image_stage_module.denoise_packed

    def patched_denoise_packed(
        dit, packed, schedule, guidance, *, sequential_cfg=False, **kwargs
    ):
        if guidance > 1.0:
            return original_denoise_packed(
                dit, packed, schedule, guidance, sequential_cfg=sequential_cfg, **kwargs
            )
        transition = kwargs.get("transition")
        half = packed.num_samples // 2
        conditional = packed.slice_samples(half, packed.num_samples)
        for step in range(len(schedule) - 1):
            conditional.timesteps["image"].fill_(schedule[step].item())
            velocity = dit(packed=conditional)["image"]
            sample = conditional.data["image"]
            if transition is None:
                delta = (schedule[step + 1] - schedule[step]).item()
                conditional.data["image"] = sample + delta * velocity
            else:
                conditional.data["image"] = transition(
                    step=step, sample=sample, velocity=velocity
                )
        return conditional.data["image"]

    monkeypatch.setattr(
        flux3_image_stage_module, "denoise_packed", patched_denoise_packed
    )

    serving_req = _make_request(rollout=False, steps=3, guidance_scale=1.0)
    _make_stage(_FakeFlux3DiT(), package, server_args).forward(serving_req, server_args)
    rollout_req = _make_request(
        rollout=True,
        steps=3,
        guidance_scale=1.0,
        rollout_sde_type="ode",
        rollout_log_prob_no_const=True,
        rollout_return_dit_trajectory=True,
    )
    _make_stage(_FakeFlux3DiT(), package, server_args).forward(rollout_req, server_args)

    assert torch.equal(rollout_req.latents, serving_req.latents)
    assert rollout_req.rollout_trajectory_data.streams[
        PRIMARY_STREAM
    ].dit_trajectory.latents.shape == (1, 4, 4, 4)


def test_rollout_admission_and_grouped_request_guards(cpu_stage_env):
    """Rejects unsupported rollout modes (`i2i`, `flow_map`), executes grouped
    rollout requests per item, and keeps heterogeneous grouped serving intact."""
    base_config = Flux3ImagePipelineConfig(
        flux3_package=SimpleNamespace(config=_make_package_config(steps=2))
    )
    flow_map_config = Flux3ImagePipelineConfig(
        flux3_package=SimpleNamespace(config=_make_package_config(flow_map=True))
    )

    Flux3ImageSamplingParams(
        prompt="p", rollout=True, num_outputs_per_prompt=2
    )._validate_with_pipeline_config(base_config)
    with pytest.raises(ValueError, match="t2i only"):
        Flux3ImageSamplingParams(
            prompt="p", rollout=True, flux3_mode="i2i"
        )._validate_with_pipeline_config(base_config)
    with pytest.raises(ValueError, match="t2i only"):
        Flux3ImageSamplingParams(
            prompt="p", rollout=True, image_path="ref.png"
        )._validate_with_pipeline_config(base_config)
    with pytest.raises(ValueError, match="flow-map"):
        Flux3ImageSamplingParams(
            prompt="p", rollout=True
        )._validate_with_pipeline_config(flow_map_config)

    package = _make_package_config(steps=2)
    server_args = _make_server_args(package)
    stage = _make_stage(_FakeFlux3DiT(), package, server_args)

    # Direct stage calls repeat flow_map and i2i rejection instead of failing silently.
    i2i_req = _make_request(rollout=True, steps=2)
    i2i_req.extra["flux3_condition"] = (torch.zeros(2, 4), torch.zeros(2, 4))
    with pytest.raises(ValueError, match="t2i only"):
        stage.forward(i2i_req, server_args)

    flow_map_package = _make_package_config(flow_map=True, steps=2)
    flow_map_server_args = _make_server_args(flow_map_package)
    flow_map_req = _make_request(rollout=True, steps=2, guidance_scale=1.0)
    flow_map_req.extra["flux3_text"] = [flow_map_req.extra["flux3_text"][1]]
    with pytest.raises(ValueError, match="flow-map"):
        _make_stage(_FakeFlux3DiT(), flow_map_package, flow_map_server_args).forward(
            flow_map_req, flow_map_server_args
        )

    # Grouped rollout falls back per request so every item gets its own trajectory.
    rollout_req = _make_request(
        rollout=True,
        steps=2,
        seed=11,
        rollout_sde_type="ode",
        rollout_log_prob_no_const=True,
        rollout_return_dit_trajectory=True,
    )
    serving_req = _make_request(rollout=False, steps=2, seed=12)
    mixed = stage.run_grouped_requests([rollout_req, serving_req], server_args)
    assert mixed[0].rollout_trajectory_data is not None
    assert mixed[1].rollout_trajectory_data is None

    # Heterogeneous grouped serving requests must stay unaffected.
    req_a = _make_request(rollout=False, steps=2, num_outputs_per_prompt=2)
    req_b = _make_request(rollout=False, steps=2, num_outputs_per_prompt=1)
    req_b.sampling_params.width = 48
    grouped = stage.run_grouped_requests([req_a, req_b], server_args)
    assert grouped[0].latents.shape == (8, 4)
    assert grouped[1].latents.shape == (6, 4)

    # Non-DecodingStage opt-in: Flux3ImageDecodeStage honors skip_decode without
    # running the VAE, while stages without skip_decode_supported stay rejected.
    class _UnusedVAE(torch.nn.Module):
        def decode(self, *_args, **_kwargs):
            raise AssertionError("VAE decode must not run when output is skipped")

    decode_stage = Flux3ImageDecodeStage(_UnusedVAE(), package)
    decode_stage.server_args = server_args
    skip_req = _make_request(
        rollout=True,
        steps=2,
        rollout_sde_type="ode",
        rollout_log_prob_no_const=True,
        rollout_return_dit_trajectory=True,
        rollout_return_generated_output=False,
    )
    stage.forward(skip_req, server_args)
    assert (
        _skip_decode_error([stage, decode_stage], [skip_req], disagg_mode=False) is None
    )
    assert (
        _skip_decode_error([stage, decode_stage], [skip_req], disagg_mode=True)
        == SKIP_DECODE_UNSUPPORTED_ERROR
    )
    assert (
        _skip_decode_error([decode_stage, stage], [skip_req], disagg_mode=False)
        == SKIP_DECODE_UNSUPPORTED_ERROR
    )
    for skipped_output in (
        decode_stage.forward(skip_req, server_args),
        decode_stage.run_grouped_requests([skip_req], server_args)[0],
    ):
        assert skipped_output.generated_output_skipped is True
        assert skipped_output.output is None
        assert (
            skipped_output.rollout_trajectory_data is skip_req.rollout_trajectory_data
        )


def test_rollout_text_encoding_isolates_cold_cache_misses():
    """Rollout encodes each missed prompt at batch size 1; serving keeps miss batching."""

    class _RecordingEncoder:
        def __init__(self):
            self.calls: list[list[str]] = []

        def encode_batch(self, texts: list[str]):
            self.calls.append(list(texts))
            return [
                (torch.full((2, 4), float(len(t))), torch.zeros(2, 4, dtype=torch.long))
                for t in texts
            ]

    package_config = _make_package_config(flow_map=False)
    server_args = _make_server_args(package_config)
    server_args.stage_deployment = False

    rollout_encoder = _RecordingEncoder()
    rollout_stage = Flux3ImageTextEncodeStage(rollout_encoder, package_config)
    rollout_req = Req(
        sampling_params=Flux3ImageSamplingParams(),
        prompt="a red fox",
        negative_prompt="",
        height=64,
        width=64,
        num_inference_steps=4,
        rollout=True,
    )
    rollout_stage.forward(rollout_req, server_args)
    assert rollout_encoder.calls == [[""], ["a red fox"]]

    serving_encoder = _RecordingEncoder()
    serving_stage = Flux3ImageTextEncodeStage(serving_encoder, package_config)
    serving_req = Req(
        sampling_params=Flux3ImageSamplingParams(),
        prompt="a red fox",
        negative_prompt="",
        height=64,
        width=64,
        num_inference_steps=4,
        rollout=False,
    )
    serving_stage.forward(serving_req, server_args)
    assert serving_encoder.calls == [["", "a red fox"]]
