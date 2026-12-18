# SPDX-License-Identifier: Apache-2.0
"""Numerical contract for request-static H3 denoise metadata."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MINIMAX_H3_ADALN_MODALITY_NUM,
)
from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
    MiniMaxH3DenoiseBranch,
    _build_local_embedding_layout,
    _minimax_h3_update_target_rows_,
    minimax_h3_denoise_loop,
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


@pytest.mark.parametrize(
    "sigmas", [[1.0], [1.0, 1.0, 0.0], [0.5, 0.8, 0.0], [1.0, float("nan")]]
)
def test_res_rejects_invalid_schedules(sigmas):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.sampling import (
        MiniMaxH3RESHistory,
    )

    with pytest.raises(ValueError):
        MiniMaxH3RESHistory(sigmas)


def test_res_integrates_denoised_estimate_linear_in_log_sigma():
    """An affine denoised estimate has an independently integrable ODE."""
    import math

    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.sampling import (
        MiniMaxH3RESHistory,
    )

    sigmas = [1.0, 0.8, 0.3, 0.1, 0.0]
    history = MiniMaxH3RESHistory(sigmas)
    state = torch.tensor([2.0], dtype=torch.float64)
    a, b = 0.4, 0.7
    history.update(state, torch.tensor([a], dtype=torch.float64), 0)
    # Caller supplies the Euler startup update.
    state.copy_(0.8 * state + 0.2 * a)
    for step in (1, 2):
        curr, nxt = sigmas[step : step + 2]
        d = a + b * math.log(curr)
        ratio = nxt / curr
        h = math.log(curr / nxt)
        expected = ratio * state + (1 - ratio) * d + b * (1 - ratio - h)
        assert history.update(state, torch.tensor([d], dtype=torch.float64), step)
        torch.testing.assert_close(state, expected, atol=1e-14, rtol=1e-14)
    assert not history.update(
        state, torch.tensor([a + b * math.log(0.1)], dtype=torch.float64), 3
    )
    assert history.previous is None
    with pytest.raises(ValueError, match="once, in order"):
        history.update(state, state, 3)


def test_res_rejects_broadcastable_denoised_shape():
    """Broadcasting must not silently change a modality's denoised estimate."""
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.sampling import (
        MiniMaxH3RESHistory,
    )

    history = MiniMaxH3RESHistory([1.0, 0.5, 0.0])
    with pytest.raises(ValueError, match="denoised shapes"):
        history.update(torch.ones(2, 96), torch.ones(1, 96), 0)
    assert history.step_index == 0
    assert history.previous is None


@pytest.mark.parametrize(
    "sampler,rollout,error",
    [
        ("unknown", False, "sampler must be"),
        ("res_multistep", True, "does not support rollout"),
    ],
)
def test_res_sampling_params_reject_unsupported_requests(sampler, rollout, error):
    from sglang.multimodal_gen.configs.sample.minimax_h3 import (
        MiniMaxH3SamplingParams,
    )

    with pytest.raises(ValueError, match=error):
        params = MiniMaxH3SamplingParams(task="t2va", sampler=sampler, rollout=rollout)
        params._validate()


def test_res_sampler_is_explicitly_lowered_from_video_request():
    from sglang.multimodal_gen.configs.sample.minimax_h3 import (
        MiniMaxH3SamplingParams,
    )
    from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
        VideoGenerationsRequest,
    )

    assert "sampler" in MiniMaxH3SamplingParams.video_request_extra_fields()
    for sampler in ("euler", "res_multistep"):
        request = VideoGenerationsRequest(
            prompt="a dog on a beach",
            task="t2va",
            conditions=[],
            target={"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 5},
            sampler=sampler,
        )
        lowered = MiniMaxH3SamplingParams.lower_video_request_kwargs(request, {})
        assert lowered["sampler"] == sampler
    lowered = MiniMaxH3SamplingParams.lower_video_request_kwargs(
        VideoGenerationsRequest(prompt="a dog on a beach", task="t2va"), {}
    )
    assert lowered["sampler"] == "euler"


@pytest.mark.parametrize("mode", ["t2va", "fl2va", "ref2va"])
def test_res_full_loop_preserves_anchors_and_one_forward_per_step(mode):
    branch = _branch(mode)
    video = torch.ones(branch.img_pos.numel(), 96)
    audio = torch.ones(branch.audio_pos.numel(), 32)
    calls = []

    def forward(_model, _kwargs, step):
        calls.append(step)
        return (
            torch.full((int(branch.update_mask.sum()), 96), 0.2),
            torch.full((branch.audio_pos.numel(), 32), -0.3),
        )

    kwargs = {
        "model": SimpleNamespace(prepare_adaln_plans=lambda _: None),
        "model_forward": forward,
        "positive": branch,
        "initial_video_rows": video,
        "initial_audio_rows": audio,
        "keyframe_cond_rows": video[: branch.video_target_start]
        if branch.video_target_start
        else None,
        "audio_ref_rows": audio[: branch.audio_target_start]
        if branch.audio_target_start
        else None,
        "sigmas_video": [1.0, 0.7, 0.2, 0.0],
        "sigmas_audio": [1.0, 0.8, 0.1, 0.0],
        "device": torch.device("cpu"),
        "sampler": "res_multistep",
    }
    result = minimax_h3_denoise_loop(**kwargs)
    assert calls == [0, 1, 2]
    torch.testing.assert_close(
        result[0][: branch.video_target_start], video[: branch.video_target_start]
    )
    torch.testing.assert_close(
        result[1][: branch.audio_target_start], audio[: branch.audio_target_start]
    )
    # Running again must not reuse the previous request's solver history.
    repeated = minimax_h3_denoise_loop(**kwargs)
    for first, second in zip(result, repeated):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    # Two intervals are both endpoints: RES must preserve Euler bit for bit.
    kwargs["sigmas_video"] = [1.0, 0.2, 0.0]
    kwargs["sigmas_audio"] = [1.0, 0.1, 0.0]
    res = minimax_h3_denoise_loop(**kwargs)
    kwargs["sampler"] = "euler"
    euler = minimax_h3_denoise_loop(**kwargs)
    for first, second in zip(res, euler):
        torch.testing.assert_close(first, second, rtol=0, atol=0)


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
