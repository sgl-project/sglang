# SPDX-License-Identifier: Apache-2.0
"""Numerical contracts of the H3 denoise loop: request-static metadata, the
serving target-row update, and the rollout through the shared controllers."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MINIMAX_H3_ADALN_MODALITY_NUM,
)
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
    MiniMaxH3PipelineConfig,
)
from sglang.multimodal_gen.configs.post_training.rl_rollout import (
    AUDIO_STREAM,
    PRIMARY_STREAM,
)
from sglang.multimodal_gen.configs.sample.minimax_h3 import MiniMaxH3SamplingParams
from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
    MiniMaxH3DenoiseBranch,
    _build_local_embedding_layout,
    _minimax_h3_update_target_rows_,
    minimax_h3_denoise_loop,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.minimax_h3_rollout import (
    finalize_minimax_h3_rollout,
    minimax_h3_rollout_step_kwargs,
    prepare_minimax_h3_rollout,
    record_minimax_h3_rollout_env,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
    minimax_h3_packed_sequence,
    minimax_h3_packed_sequence_ref2va_blocks,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages import (
    denoising,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.denoising import (
    MiniMaxH3DenoisingStage,
    _build_cube_attn_metadata,
    _precompute_refined_prompt_embeds,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.time_request import (
    minimax_h3_time_shift_sigmas,
)
from sglang.multimodal_gen.runtime.post_training.rollout_hooks import rollout_scope

_SP_IDENTITY_PIPELINE_CONFIG = SimpleNamespace(
    shard_latents_for_sp=lambda batch, latents: (latents, False)
)


def _minimax_h3_rf_v_to_x0(
    xt: torch.Tensor,
    v: torch.Tensor,
    timestep: torch.Tensor,
) -> torch.Tensor:
    cond_t = timestep.to(device=xt.device, dtype=xt.dtype)
    while cond_t.ndim < xt.ndim:
        cond_t = cond_t.unsqueeze(-1)
    sigma_t = 1 - cond_t
    return xt + sigma_t * v


def _minimax_h3_euler_eta0_step(
    state: torch.Tensor,
    denoised: torch.Tensor,
    *,
    sigma_curr: float,
    sigma_ratio: torch.Tensor,
) -> torch.Tensor:
    if sigma_curr == 0.0:
        return state
    compute_dtype = torch.float32
    if state.dtype not in (torch.float16, torch.bfloat16):
        compute_dtype = state.dtype
    ratio = sigma_ratio.to(device=state.device, dtype=compute_dtype)
    out = ratio * state.to(dtype=compute_dtype) + (1.0 - ratio) * denoised.to(
        dtype=compute_dtype
    )
    return out.to(dtype=state.dtype)


def _branch(
    mode: str, token_tags: torch.Tensor | None = None
) -> MiniMaxH3DenoiseBranch:
    common = dict(text_len=3, latent_t=2, latent_h=4, latent_w=4, audio_t=3)
    if mode == "t2va":
        packed = minimax_h3_packed_sequence(
            **common,
            include_keyframe_cond=False,
        )
    elif mode == "fl2va":
        packed = minimax_h3_packed_sequence(
            **common,
            include_keyframe_cond=True,
            keyframe_frame_indices=[0, -1],
            frame_count=5,
        )
    else:
        packed = minimax_h3_packed_sequence_ref2va_blocks(
            **common,
            ref_blocks=[
                {"kind": "image", "latent_h": 4, "latent_w": 4},
                {"kind": "audio", "ref_audio_t": 2},
            ],
        )
    return MiniMaxH3DenoiseBranch(
        packed=packed,
        text_embeddings=torch.zeros(3, 5120),
        token_tags=packed["token_tags"] if token_tags is None else token_tags,
        device=torch.device("cpu"),
    )


def test_full_loop_accepts_out_of_tree_platform():
    """Accept OOT platforms without loading a model or accessing hardware."""

    class DeviceLookupReached(Exception):
        pass

    platform = Mock()
    for kind in ("cuda", "hip", "cpu", "mps", "npu", "xpu"):
        getattr(platform, f"is_{kind}").return_value = False
    platform.is_out_of_tree.return_value = True
    platform.get_local_torch_device.side_effect = DeviceLookupReached
    stage = MiniMaxH3DenoisingStage.__new__(MiniMaxH3DenoisingStage)

    with (
        patch.object(denoising, "current_platform", platform),
        patch.object(denoising, "_resolve_full_loop_context"),
        pytest.raises(DeviceLookupReached),
    ):
        stage._run_full_loop(None, None)
    platform.get_local_torch_device.assert_called_once_with()


def test_time_shift_sigmas_build_exact_denoise_step_count():
    for num_steps in (1, 2, 10, 50):
        for shift_scale in (3.0, 12.0):
            sigmas = minimax_h3_time_shift_sigmas(
                num_steps=num_steps,
                shift_scale=shift_scale,
            )

            assert len(sigmas) == num_steps + 1
            assert sigmas[0] == 1.0
            assert sigmas[-1] == 0.0
            assert all(
                current > following for current, following in zip(sigmas, sigmas[1:])
            )
            # Independent closed form for N Euler intervals, including sigma=0.
            expected = [
                shift_scale
                * (num_steps - i)
                / (num_steps + (shift_scale - 1) * (num_steps - i))
                for i in range(num_steps + 1)
            ]
            torch.testing.assert_close(
                torch.tensor(sigmas), torch.tensor(expected), rtol=0, atol=2e-7
            )


def test_precomputed_timestep_plan_matches_full_unique_reference():
    """Preplanning must preserve fp32 collisions and every packed row class."""

    for mode in ("t2va", "fl2va", "ref2va"):
        branch = _branch(mode)
        assert branch.static_kwargs["skip_mask_out_condition"]
        assert "token_tags" not in branch.static_kwargs
        assert not bool((branch.static_kwargs["block_token_tags"] < 0).any())
        torch.testing.assert_close(
            branch.static_kwargs["img_pos_for_infer_output_info"]["position_ids"],
            branch.img_pos_dev[branch.update_mask_dev],
            rtol=0,
            atol=0,
        )
        video_steps = [0.75, 0.1]
        audio_steps = [0.625, 0.2]
        plan = branch.prepare_timestep_plan(
            video_timesteps=video_steps,
            audio_timesteps=audio_steps,
            imgvid_cond_noise_aug=0.6,
            audio_ref_cond_noise_aug=0.4,
        )

        assert branch.static_kwargs["packed_seq_params"]["cu_seqlens_q_host"] == tuple(
            int(value)
            for value in branch.static_kwargs["packed_seq_params"][
                "cu_seqlens_q"
            ].tolist()
        )
        assert branch.static_kwargs["refiner_packed_seq_params"][
            "cu_seqlens_q_host"
        ] == (0, 3, 3)

        for step, (video_t, audio_t) in enumerate(
            zip(video_steps, audio_steps, strict=True)
        ):
            reference = torch.full((branch.seq_len,), video_t, dtype=torch.float32)
            reference[branch.img_cond_seq_idx] = max(video_t, 0.6)
            reference[branch.audio_target_seq_idx] = audio_t
            reference[branch.audio_ref_seq_idx] = max(audio_t, 0.4)
            expected = torch.unique(reference, sorted=True, return_inverse=True)
            assert plan[step].fp32_bits == tuple(expected[0].view(torch.int32).tolist())
            torch.testing.assert_close(plan[step][0], expected[0], rtol=0, atol=0)
            torch.testing.assert_close(plan[step][1], expected[1], rtol=0, atol=0)
            torch.testing.assert_close(
                plan[step][2],
                branch.static_kwargs["block_token_tags"]
                + expected[1] * MINIMAX_H3_ADALN_MODALITY_NUM,
                rtol=0,
                atol=0,
            )

        repeated_plan = branch.prepare_timestep_plan(
            video_timesteps=[0.0, 0.1, 0.2],
            audio_timesteps=[0.0, 0.2, 0.4],
            imgvid_cond_noise_aug=0.999,
            audio_ref_cond_noise_aug=1.0,
        )
        assert repeated_plan[1][1] is repeated_plan[2][1]
        assert repeated_plan[1][2] is repeated_plan[2][2]


def test_inplace_target_update_matches_scheduler_math():
    generator = torch.Generator().manual_seed(7)
    for sigma_curr, sigma_next in ((1.0, 0.7), (0.2, 0.0), (0.0, 0.0)):
        state = torch.randn(11, 32, generator=generator)
        velocity = torch.randn(11, 32, generator=generator)
        timestep = torch.tensor(1.0 - sigma_curr)
        ratio = torch.tensor(0.0 if sigma_curr == 0.0 else sigma_next / sigma_curr)
        denoised = _minimax_h3_rf_v_to_x0(state, velocity, timestep)
        expected = _minimax_h3_euler_eta0_step(
            state,
            denoised,
            sigma_curr=sigma_curr,
            sigma_ratio=ratio,
        )

        actual = state.clone()
        velocity_scratch = velocity.clone()
        _minimax_h3_update_target_rows_(
            actual,
            velocity_scratch,
            sigma_t=1.0 - timestep,
            sigma_curr=sigma_curr,
            sigma_ratio=ratio,
            one_minus_sigma_ratio=1.0 - ratio,
            denoised_scratch=torch.empty_like(actual),
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_local_text_layout_is_a_contiguous_prefix_per_ulysses_rank():
    for mode in ("t2va", "fl2va", "ref2va"):
        branch = _branch(mode)
        text_len = int(branch.static_kwargs["prompt_embeds"].shape[0])
        for world_size in (1, 2, 4, 8):
            for rank in range(world_size):
                layout = _build_local_embedding_layout(
                    seq_len=branch.seq_len,
                    text_pos=torch.arange(text_len),
                    img_pos=branch.img_pos,
                    audio_pos=branch.audio_pos,
                    world_size=world_size,
                    rank=rank,
                    device=torch.device("cpu"),
                )
                start = int(layout["text_source_start"])
                stop = int(layout["text_source_stop"])
                row_start = rank * (branch.seq_len // world_size)
                expected = torch.nonzero(
                    (torch.arange(text_len) >= row_start)
                    & (
                        torch.arange(text_len)
                        < row_start + branch.seq_len // world_size
                    )
                ).view(-1)
                assert expected.tolist() == list(range(start, stop))


def test_rank_local_token_tags_match_reference_slice():
    for mode in ("t2va", "fl2va", "ref2va"):
        seq_len = _branch(mode).seq_len
        token_tags = torch.arange(seq_len, dtype=torch.long) - seq_len // 2
        for world_size in (1, 2, 4, 8):
            for rank in range(world_size):
                with patch(
                    "sglang.multimodal_gen.runtime.pipelines_core.stages."
                    "model_specific_stages.minimax_h3.denoise_loop.get_ulysses_ctx",
                    return_value=(world_size, rank),
                ):
                    branch = _branch(mode, token_tags=token_tags)
                local_rows = branch.seq_len // world_size
                expected = token_tags[
                    rank * local_rows : (rank + 1) * local_rows
                ].clamp(min=0)
                torch.testing.assert_close(
                    branch.static_kwargs["block_token_tags"], expected, rtol=0, atol=0
                )


def test_cube_metadata_builder_uses_packed_layout_and_validates_step_count():
    packed = minimax_h3_packed_sequence(
        text_len=3,
        latent_t=2,
        latent_h=8,
        latent_w=8,
        audio_t=3,
        include_keyframe_cond=False,
    )
    server_args = SimpleNamespace(
        attention_backend="cube_sparse_attn",
        component_attention_backends={},
        attention_backend_config={
            "local_cube_size": [4, 4, 4],
            "topk_ratio_list": [1.0, 0.5],
        },
    )

    metadata = _build_cube_attn_metadata(
        server_args,
        packed=packed,
        num_steps=2,
        device=torch.device("cpu"),
    )
    assert metadata.topk_ratio_list == [1.0, 0.5]
    assert metadata.precomputed.layout.cube_token_size == 64

    with pytest.raises(ValueError, match="denoise steps"):
        _build_cube_attn_metadata(
            server_args,
            packed=packed,
            num_steps=3,
            device=torch.device("cpu"),
        )


def test_cube_metadata_follows_transformer_backend_override():
    packed = minimax_h3_packed_sequence(
        text_len=3,
        latent_t=2,
        latent_h=8,
        latent_w=8,
        audio_t=3,
        include_keyframe_cond=False,
    )
    server_args = SimpleNamespace(
        attention_backend="fa",
        component_attention_backends={"transformer": "cube_sparse_attn"},
        attention_backend_config={
            "local_cube_size": [4, 4, 4],
            "topk_ratio_list": [0.5],
        },
    )
    assert (
        _build_cube_attn_metadata(
            server_args,
            packed=packed,
            num_steps=1,
            device=torch.device("cpu"),
        )
        is not None
    )

    server_args.attention_backend = "cube_sparse_attn"
    server_args.component_attention_backends["transformer"] = "fa"
    assert (
        _build_cube_attn_metadata(
            server_args,
            packed=packed,
            num_steps=1,
            device=torch.device("cpu"),
        )
        is None
    )


def test_cube_metadata_is_updated_per_step():
    branch = _branch("t2va")
    metadata = SimpleNamespace(current_timestep=-1, topk_ratio_list=[1.0, 0.25])
    seen = []

    def model_forward(_model, _kwargs, step):
        seen.append((step, metadata.current_timestep))
        return (
            torch.zeros(int(branch.update_mask.sum()), 96),
            torch.zeros(branch.audio_pos.numel(), 32),
        )

    minimax_h3_denoise_loop(
        model=SimpleNamespace(prepare_adaln_plans=lambda _: None),
        model_forward=model_forward,
        positive=branch,
        initial_video_rows=torch.zeros(branch.img_pos.numel(), 96),
        initial_audio_rows=torch.zeros(branch.audio_pos.numel(), 32),
        keyframe_cond_rows=None,
        sigmas_video=[1.0, 0.5, 0.0],
        sigmas_audio=[1.0, 0.5, 0.0],
        device=torch.device("cpu"),
        attn_metadata=metadata,
    )

    assert seen == [(0, 0), (1, 1)]


@pytest.mark.parametrize("precision", ["bf16", "fp8"])
@pytest.mark.parametrize("use_model_forward", [False, True])
def test_frozen_fa_metadata_preserves_step_context(precision, use_model_forward):
    from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_fa import (
        AscendFAMetadataBuilder,
    )

    branch = _branch("t2va")
    config = {"precision": precision, "head_chunk_size": 4, "qk_rotation": True}
    if precision == "fp8":
        config["fp8_fa_mode"] = "C8V16_TILING512"
    metadata = AscendFAMetadataBuilder().build(attention_backend_config=config)
    seen = []

    class Model:
        def prepare_adaln_plans(self, _):
            return None

        def __call__(self, **_kwargs):
            context = get_forward_context()
            seen.append((context.current_timestep, context.attn_metadata))
            return (
                torch.zeros(int(branch.update_mask.sum()), 96),
                torch.zeros(branch.audio_pos.numel(), 32),
            )

    batch = SimpleNamespace()
    stage = MiniMaxH3DenoisingStage.__new__(MiniMaxH3DenoisingStage)

    def model_forward(model, kwargs, step):
        return stage._forward_dit(
            model, kwargs, step, batch=batch, attn_metadata=metadata
        )

    with patch.object(
        MiniMaxH3DenoisingStage, "_maybe_get_bcg_runner", return_value=None
    ):
        minimax_h3_denoise_loop(
            model=Model(),
            model_forward=model_forward if use_model_forward else None,
            positive=branch,
            initial_video_rows=torch.zeros(branch.img_pos.numel(), 96),
            initial_audio_rows=torch.zeros(branch.audio_pos.numel(), 32),
            keyframe_cond_rows=None,
            sigmas_video=[1.0, 0.5, 0.0],
            sigmas_audio=[1.0, 0.5, 0.0],
            device=torch.device("cpu"),
            attn_metadata=metadata,
        )

    assert [step for step, _ in seen] == [0, 1]
    assert all(actual is metadata for _, actual in seen)
    assert metadata == AscendFAMetadataBuilder().build(attention_backend_config=config)


def test_native_dit_forward_publishes_cube_metadata_in_forward_context():
    metadata = SimpleNamespace(current_timestep=0, topk_ratio_list=[0.5])
    batch = SimpleNamespace()

    def model(**_kwargs):
        context = get_forward_context()
        assert context.current_timestep == 0
        assert context.attn_metadata is metadata
        assert context.forward_batch is batch
        return torch.zeros(1, 96), torch.zeros(1, 32)

    stage = MiniMaxH3DenoisingStage.__new__(MiniMaxH3DenoisingStage)
    with patch.object(
        MiniMaxH3DenoisingStage,
        "_maybe_get_bcg_runner",
        return_value=None,
    ):
        video, audio = stage._forward_dit(
            model,
            {},
            0,
            batch=batch,
            attn_metadata=metadata,
        )
    assert video.shape == (1, 96)
    assert audio.shape == (1, 32)


def test_grouped_outputs_share_prompt_refinement():
    class Refiner:
        calls = 0

        def refine_prompt_embeds(self, prompt_embeds, refiner_cu, *, device):
            del refiner_cu
            self.calls += 1
            return torch.ones(
                prompt_embeds.shape[0], 5376, dtype=prompt_embeds.dtype, device=device
            )

    model = Refiner()
    conditioning = {}
    first, second = _branch("t2va"), _branch("t2va")

    for branch in (first, second):
        assert _precompute_refined_prompt_embeds(
            model,
            branch,
            device=torch.device("cpu"),
            shared_conditioning=conditioning,
        )

    assert model.calls == 1
    assert first.static_kwargs["prompt_embeds"] is second.static_kwargs["prompt_embeds"]


@pytest.fixture
def single_sp_rank(monkeypatch):
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.post_training.sp_utils.get_sp_world_size",
        lambda: 1,
    )


def _step_velocities(branch: MiniMaxH3DenoiseBranch, step: int):
    """The (video target, audio) velocities of a DiT that ignores its inputs."""
    generator = torch.Generator().manual_seed(100 + step)
    return (
        torch.randn(int(branch.update_mask.sum()), 96, generator=generator),
        torch.randn(branch.audio_pos.numel(), 32, generator=generator),
    )


def _run_t2va_loop(batch: Req):
    """The denoising stage's rollout calls around the loop, on a t2va layout."""
    branch = _branch("t2va")
    # On the shift-2.5 grid 1 - fp32(1 - sigma) differs from fp32(sigma), so a
    # rollout ODE step built from other operands than the loop's shows up.
    sigmas = {
        name: minimax_h3_time_shift_sigmas(num_steps=4, shift_scale=shift)
        for name, shift in (("video", 2.5), ("audio", 3.0))
    }
    noise = torch.Generator().manual_seed(1)
    initial_video = torch.randn(branch.img_pos.numel(), 96, generator=noise)
    initial_audio = torch.randn(branch.audio_pos.numel(), 32, generator=noise)
    with rollout_scope(batch):
        sigmas_video, sigmas_audio = prepare_minimax_h3_rollout(
            batch,
            sigmas_video=sigmas["video"],
            sigmas_audio=sigmas["audio"],
            initial_video_rows=initial_video,
            initial_audio_rows=initial_audio,
            device=torch.device("cpu"),
            pipeline_config=_SP_IDENTITY_PIPELINE_CONFIG,
        )
        video_rows, audio_rows = minimax_h3_denoise_loop(
            model=SimpleNamespace(prepare_adaln_plans=lambda _: None),
            model_forward=lambda _model, _kwargs, step: _step_velocities(branch, step),
            positive=branch,
            initial_video_rows=initial_video,
            initial_audio_rows=initial_audio,
            keyframe_cond_rows=None,
            sigmas_video=sigmas_video,
            sigmas_audio=sigmas_audio,
            device=torch.device("cpu"),
            **minimax_h3_rollout_step_kwargs(
                batch,
                sigmas_video=sigmas_video,
                sigmas_audio=sigmas_audio,
                device=torch.device("cpu"),
            ),
        )
        finalize_minimax_h3_rollout(
            batch,
            video_rows=video_rows,
            audio_rows=audio_rows,
            positive=branch,
            num_inference_steps=len(sigmas_video) - 1,
            pipeline_config=_SP_IDENTITY_PIPELINE_CONFIG,
        )
    return branch, sigmas_video, sigmas_audio, video_rows, audio_rows


def _rollout_request(**rollout_args) -> Req:
    batch = Req(
        sampling_params=MiniMaxH3SamplingParams(
            prompt="test",
            task="t2va",
            rollout=True,
            rollout_return_dit_trajectory=True,
            **rollout_args,
        )
    )
    batch.generator = [torch.Generator().manual_seed(0)]
    return batch


def test_ode_rollout_is_the_serving_loop_bit_for_bit(single_sp_rank):
    """An ODE rollout of both streams must leave every row exactly where serving
    does: the controllers run the loop's own update on ODE steps, not their Euler
    form, and each stream's trajectory ends on its final rows."""
    *_, serving_video, serving_audio = _run_t2va_loop(
        Req(sampling_params=MiniMaxH3SamplingParams(prompt="test"))
    )
    batch = _rollout_request(
        rollout_extra_streams=(AUDIO_STREAM,),
        rollout_sde_type="ode",
        rollout_log_prob_no_const=True,
    )
    branch, _, _, video, audio = _run_t2va_loop(batch)

    assert torch.equal(video, serving_video)
    assert torch.equal(audio, serving_audio)
    streams = batch.rollout_trajectory_data.streams
    for stream, rows, target_slice in (
        (PRIMARY_STREAM, video, branch.video_target_slice),
        (AUDIO_STREAM, audio, branch.audio_target_slice),
    ):
        latents = streams[stream].dit_trajectory.latents
        assert torch.equal(latents[0, -1], rows[target_slice])


@pytest.mark.parametrize(
    "sde_type, extra_streams", [("cps", ()), ("ode", (AUDIO_STREAM,))]
)
def test_stopped_rollout_records_each_step_and_lands_on_x0(
    single_sp_rank, sde_type, extra_streams
):
    """A stop at step i cuts both grids and ends on x_i's x0 prediction, also on the
    ODE path, whose update reads the cut grid. The recorded x_0..x_i are distinct
    although the loop updates its rows in place."""
    stop_step_index = 1
    batch = _rollout_request(
        rollout_extra_streams=extra_streams,
        rollout_sde_type=sde_type,
        rollout_noise_level=1.0,
        rollout_log_prob_no_const=True,
        rollout_stop_step_index=stop_step_index,
    )
    branch, sigmas_video, sigmas_audio, video, _ = _run_t2va_loop(batch)

    assert len(sigmas_audio) == stop_step_index + 2
    streams = batch.rollout_trajectory_data.streams
    assert set(streams) == {PRIMARY_STREAM, *extra_streams}
    latents = streams[PRIMARY_STREAM].dit_trajectory.latents[0]
    assert latents.shape[0] == stop_step_index + 2
    for index in range(stop_step_index + 1):
        assert not torch.equal(latents[index], latents[index + 1])
    velocity, _ = _step_velocities(branch, stop_step_index)
    sigma_i = sigmas_video[stop_step_index]
    x0_prediction = latents[stop_step_index] + sigma_i * velocity
    torch.testing.assert_close(latents[-1], x0_prediction, rtol=0, atol=1e-5)
    assert torch.equal(video[branch.video_target_slice], latents[-1])


def test_env_carries_reference_rows_only_for_a_request_that_pins_them():
    """miles_diffusion's H3 replay reads reference rows whenever h3_reference_visual
    is present and then writes both kinds, so a request that pins condition rows
    exports both (an absent kind empty) and a t2va request neither; a key missing
    from the pipeline config's registration would be dropped silently."""

    def recorded_env(reference_visual_rows):
        batch = Req(
            sampling_params=MiniMaxH3SamplingParams(
                prompt="test", rollout=True, rollout_return_denoising_env=True
            )
        )
        with rollout_scope(batch):
            record_minimax_h3_rollout_env(
                batch,
                text_embeddings=torch.zeros(3, 8),
                packed={},
                token_tags=torch.zeros(3, dtype=torch.long),
                reference_visual_rows=reference_visual_rows,
                reference_audio_rows=None,
                imgvid_noise_aug=0.999,
                audio_noise_aug=1.0,
                pipeline_config=MiniMaxH3PipelineConfig(),
            )
            return batch._rollout_denoising_env_state.pos_cond_kwargs

    assert set(recorded_env(None)) == {
        "encoder_hidden_states",
        "h3_packed_layout",
        "h3_token_tags",
    }
    reference_visual = torch.randn(4, 96)
    env = recorded_env(reference_visual)
    assert env["h3_reference_visual"] is reference_visual
    assert env["h3_reference_audio"].shape == (0, 32)
    assert env["h3_reference_visual_timestep"] == 0.999
    assert env["h3_reference_audio_timestep"] == 1.0


def test_a_rollout_request_resolves_its_references_without_the_serving_delivery_gate():
    """A rollout returns tensors, so the gate that demands a saved file must not stand before the resolver."""
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
        prequeue,
    )

    batch = _rollout_request()
    with patch.object(prequeue, "minimax_h3_prepare_for_queue") as resolve:
        batch.sampling_params.prepare_rollout_request_for_queue(batch)
        resolve.assert_called_once_with(batch)
        with pytest.raises(ValueError, match="save_output=True"):
            batch.sampling_params.prepare_video_request_for_queue(batch)


def test_rollout_accepts_t2va_and_ref2va_only():
    """fl2va pins keyframe rows whose replay miles_diffusion has not validated."""
    for task in ("t2va", "ref2va"):
        MiniMaxH3SamplingParams(prompt="test", rollout=True, task=task)
    with pytest.raises(ValueError, match="t2va or ref2va"):
        MiniMaxH3SamplingParams(prompt="test", rollout=True, task="fl2va")


@pytest.mark.parametrize("return_denoising_env", [True, False])
def test_zero_step_rollout_short_circuits_before_dit_and_exports_uncut_schedules(
    single_sp_rank, return_denoising_env
):
    """stop_step_index=-1 exits inside record_minimax_h3_rollout_env with both
    streams' initial noise and uncut sigma/timestep schedules, without running any
    DiT step or needing a loaded transformer."""
    from sglang.multimodal_gen.runtime.post_training.rollout_hooks import (
        ZeroStepRolloutComplete,
    )

    sigmas_video = [1.0, 0.7, 0.4, 0.0]
    sigmas_audio = [1.0, 0.8, 0.3, 0.0]
    initial_video_rows = torch.randn(4, 96)
    initial_audio_rows = torch.randn(3, 32)
    batch = _rollout_request(
        rollout_extra_streams=(AUDIO_STREAM,),
        rollout_sde_type="sde",
        rollout_noise_level=0.7,
        rollout_return_denoising_env=return_denoising_env,
        rollout_return_generated_output=False,
        rollout_stop_step_index=-1,
    )
    pipeline_config = MiniMaxH3PipelineConfig()
    with pytest.raises(ZeroStepRolloutComplete):
        with rollout_scope(batch):
            cut_v, cut_a = prepare_minimax_h3_rollout(
                batch,
                sigmas_video=sigmas_video,
                sigmas_audio=sigmas_audio,
                initial_video_rows=initial_video_rows,
                initial_audio_rows=initial_audio_rows,
                device=torch.device("cpu"),
                pipeline_config=pipeline_config,
            )
            assert cut_v == [1.0]
            assert cut_a == [1.0]
            record_minimax_h3_rollout_env(
                batch,
                text_embeddings=torch.zeros(3, 8),
                packed={},
                token_tags=torch.zeros(3, dtype=torch.long),
                reference_visual_rows=None,
                reference_audio_rows=None,
                imgvid_noise_aug=0.0,
                audio_noise_aug=0.0,
                pipeline_config=pipeline_config,
            )
            raise AssertionError("zero-step rollout must exit before the DiT loop")

    data = batch.rollout_trajectory_data
    assert data is not None
    assert (data.denoising_env is not None) is return_denoising_env
    for stream, expected_rows, expected_sigmas in (
        (PRIMARY_STREAM, initial_video_rows, sigmas_video),
        (AUDIO_STREAM, initial_audio_rows, sigmas_audio),
    ):
        traj = data.streams[stream].dit_trajectory
        assert torch.equal(traj.latents[0, 0], expected_rows)
        assert traj.sigmas.tolist() == pytest.approx([expected_sigmas[0]])
        assert traj.uncut_sigmas.tolist() == pytest.approx(expected_sigmas)
        assert traj.uncut_timesteps.tolist() == pytest.approx(
            [s * 1000.0 for s in expected_sigmas[:-1]]
        )


@pytest.mark.parametrize("return_denoising_env", [True, False])
def test_zero_step_rollout_full_loop_stage_short_circuits_before_dit(
    single_sp_rank, return_denoising_env
):
    """MiniMaxH3DenoisingStage._run_full_loop must publish and short-circuit on
    rollout_stop_step_index=-1 before _begin_dit_use or touching any model attr."""
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
        MINIMAX_H3_DENOISE_STATE_EXTRA_KEY,
        MINIMAX_H3_SIGMAS_EXTRA_KEY,
        MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY,
    )

    class _BareUntouchedDiT(torch.nn.Module):
        def forward(self, *args, **kwargs):
            raise AssertionError("DiT must not be called on rollout_stop_step_index=-1")

    sigmas_video = [1.0, 0.7, 0.4, 0.0]
    sigmas_audio = [1.0, 0.8, 0.3, 0.0]
    latent_t, latent_h, latent_w, audio_t = 2, 4, 4, 3
    initial_video_rows = torch.randn(latent_t * (latent_h // 2) * (latent_w // 2), 96)
    initial_audio_rows = torch.randn(audio_t, 32)
    batch = _rollout_request(
        rollout_extra_streams=(AUDIO_STREAM,),
        rollout_sde_type="sde",
        rollout_noise_level=0.7,
        rollout_return_denoising_env=return_denoising_env,
        rollout_return_generated_output=False,
        rollout_stop_step_index=-1,
    )
    batch.timesteps = torch.tensor([1000.0, 700.0, 400.0])
    batch.prompt_embeds = [torch.zeros(1, 3, 8)]
    batch.image_embeds = []
    batch.num_inference_steps = 3
    batch.guidance_scale = 1.0
    batch.eta = 0.0
    batch.do_classifier_free_guidance = False
    batch.negative_prompt_embeds = None
    batch.extra[MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY] = {
        "positive": {
            "hidden_states": torch.randn(3, 8),
            "text_len": 3,
            "text_token_tags": torch.zeros(3, dtype=torch.long),
        }
    }
    batch.extra[MINIMAX_H3_DENOISE_STATE_EXTRA_KEY] = {
        "latent_t": latent_t,
        "latent_h": latent_h,
        "latent_w": latent_w,
        "audio_t": audio_t,
        "initial_video_rows": initial_video_rows,
        "initial_audio_rows": initial_audio_rows,
    }
    batch.extra[MINIMAX_H3_SIGMAS_EXTRA_KEY] = {
        "video": sigmas_video,
        "audio": sigmas_audio,
    }

    pipeline_config = MiniMaxH3PipelineConfig()
    server_args = SimpleNamespace(
        pipeline_config=pipeline_config,
        enable_layerwise_nvtx_marker=False,
        comfyui_mode=False,
        component_attention_backends={},
        attention_backend=None,
        attention_backend_config={},
        ring_degree=1,
        enable_breakable_cuda_graph=False,
        enable_torch_compile=False,
        cache_dit_config=None,
        dit_layerwise_offload=False,
        resolve_component_attention_backend=lambda _name: (None, None),
    )
    stage = MiniMaxH3DenoisingStage.__new__(MiniMaxH3DenoisingStage)
    stage.transformer = _BareUntouchedDiT()
    stage.transformer_2 = None
    stage.pipeline = None
    stage.server_args = server_args
    stage.stochastic_sampling = False
    stage._offloaded_dit_modules_for_compile = []
    stage._component_residency_manager = None
    stage._cache_dit_enabled = False
    stage._cache_dit_active_key = None
    stage._current_batch_is_warmup = False
    stage._current_use_nvtx = False
    stage._registered_stage_name = "denoising"
    stage._begin_dit_use = Mock(
        side_effect=AssertionError("_begin_dit_use must not run on 0-step rollout")
    )

    with (
        patch.object(
            denoising.current_platform,
            "get_local_torch_device",
            return_value=torch.device("cpu"),
        ),
        patch.object(denoising.current_platform, "is_npu", return_value=False),
        patch.object(denoising, "_build_cube_attn_metadata", return_value=None),
    ):
        result = stage(batch, server_args)

    assert result is batch
    stage._begin_dit_use.assert_not_called()
    data = batch.rollout_trajectory_data
    assert data is not None
    assert (data.denoising_env is not None) is return_denoising_env
    for stream, expected_rows, expected_sigmas in (
        (PRIMARY_STREAM, initial_video_rows, sigmas_video),
        (AUDIO_STREAM, initial_audio_rows, sigmas_audio),
    ):
        traj = data.streams[stream].dit_trajectory
        assert torch.equal(traj.latents[0, 0], expected_rows)
        assert traj.sigmas.tolist() == pytest.approx([expected_sigmas[0]])
        assert traj.uncut_sigmas.tolist() == pytest.approx(expected_sigmas)
        assert traj.uncut_timesteps.tolist() == pytest.approx(
            [s * 1000.0 for s in expected_sigmas[:-1]]
        )


def test_zero_step_rollout_rejected_when_pdd_heads_active(single_sp_rank, monkeypatch):
    """MiniMax-H3 zero-step rollout must be rejected when PDD heads are active
    (via either env var or pipeline release metadata), because PDD scales
    initial noise by sigma_0 inside the denoising loop."""
    from sglang.multimodal_gen import envs

    sigmas_video = [0.9, 0.6, 0.3, 0.0]
    sigmas_audio = [0.9, 0.6, 0.3, 0.0]
    initial_video_rows = torch.randn(4, 96)
    initial_audio_rows = torch.randn(3, 32)
    batch = _rollout_request(
        rollout_extra_streams=(AUDIO_STREAM,),
        rollout_sde_type="sde",
        rollout_noise_level=0.7,
        rollout_return_denoising_env=True,
        rollout_return_generated_output=False,
        rollout_stop_step_index=-1,
    )
    pipeline_config = MiniMaxH3PipelineConfig()

    monkeypatch.setattr(
        envs,
        "SGLANG_DIFFUSION_MINIMAX_H3_PDD_HEADS",
        "/tmp/pdd_fused_heads.safetensors",
    )
    with pytest.raises(ValueError, match="PDD heads"):
        prepare_minimax_h3_rollout(
            batch,
            sigmas_video=sigmas_video,
            sigmas_audio=sigmas_audio,
            initial_video_rows=initial_video_rows,
            initial_audio_rows=initial_audio_rows,
            device=torch.device("cpu"),
            pipeline_config=pipeline_config,
        )

    monkeypatch.setattr(envs, "SGLANG_DIFFUSION_MINIMAX_H3_PDD_HEADS", "")
    with pytest.raises(ValueError, match="PDD heads"):
        prepare_minimax_h3_rollout(
            batch,
            sigmas_video=sigmas_video,
            sigmas_audio=sigmas_audio,
            initial_video_rows=initial_video_rows,
            initial_audio_rows=initial_audio_rows,
            device=torch.device("cpu"),
            pipeline_config=pipeline_config,
            pdd_enabled=True,
        )
