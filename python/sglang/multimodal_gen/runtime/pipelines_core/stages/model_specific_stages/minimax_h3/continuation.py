# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in T2VA latent-tail continuation; one final native AV decode.

Guide/discard/append and cumulative AV geometry adapted from vLLM-Omni #7838:
57176cb794c8fd51b57a74251f42c33bbf25110d, minimax_h3/continuation.py and
packed_sequence.py (Apache-2.0). Upstream credits ComfyUI-Minimax-H3-Continuation:
https://github.com/ttulttul/ComfyUI-Minimax-H3-Continuation
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import partial

import torch

from sglang.multimodal_gen.runtime.distributed import get_world_rank
from sglang.multimodal_gen.runtime.layers.linear import (
    LinearBase,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

from .denoise_loop import MiniMaxH3DenoiseBranch, minimax_h3_denoise_loop
from .packed_sequence import (
    minimax_h3_packed_sequence,
    minimax_h3_packed_sequence_ref2va_blocks,
)
from .packed_tokens import (
    minimax_h3_unpack_audio_tokens,
    minimax_h3_unpatchify_video_tokens,
)
from .resolved_plan import minimax_h3_plan_from_batch
from .time_request import minimax_h3_video_latent_t

logger = init_logger(__name__)


def _audio_t(frame: int) -> int:
    return round(Fraction(frame * 5, 3))


@dataclass(frozen=True)
class ContinuationWindow:
    start: int
    stop: int
    overlap: int


def plan_continuation_windows(total: int, count: int) -> list[ContinuationWindow]:
    if total < 5 or (total - 5) % 17:
        raise ValueError("Latent chunking requires a 17n+5 video frame grid")
    units = (total - 5) // 17
    if not 2 <= count <= units:
        raise ValueError(
            f"Cannot split {total} frames into {count} latent chunks with new AV content"
        )

    # Keep 22 frames of guide where possible. At the densest split, retain
    # the five-frame guide and use every aligned unit for new content.
    overlap = 22 if units > count else 5
    core_units, wider = divmod((total - overlap) // 17, count)
    windows = []
    start = 0
    for index in range(count):
        core = 17 * (core_units + (index < wider))
        windows.append(
            ContinuationWindow(start, start + core + overlap, overlap if index else 0)
        )
        start += core
    return windows


def run_latent_continuation(stage, batch, server_args):
    from .stages.denoising import (
        _precompute_refined_prompt_embeds,
        _precompute_rope_cache,
        _resolve_denoise_model,
        _resolve_full_loop_context,
    )

    plan = minimax_h3_plan_from_batch(batch)
    if plan is None or plan.task != "t2va" or plan.materials:
        raise ValueError(
            "Latent continuation supports native T2VA without conditions only"
        )
    backend = (server_args.component_attention_backends or {}).get(
        "transformer", server_args.attention_backend
    )
    if (
        not current_platform.is_npu()
        or backend != "laser_attn"
        or (
            server_args.num_gpus,
            server_args.tp_size,
            server_args.ulysses_degree,
            server_args.ring_degree,
        )
        != (16, 2, 8, 1)
        or server_args.enable_cfg_parallel
        or server_args.pipeline_config.uses_subblock_attention(server_args)
        or server_args.enable_torch_compile
        or server_args.enable_breakable_cuda_graph
        or stage._cache_dit_requested_for_batch(batch)
        or stage.stochastic_sampling
        or getattr(stage, "dwd_output", False)
        or getattr(batch, "rollout", False)
        or batch.sampling_params.enable_spectrum
    ):
        raise ValueError(
            "Latent chunking requires eager dense BF16 Ascend T2VA "
            "with LaserAttention, TP2/Ulysses8/Ring1, and Cache-DiT disabled"
        )
    ctx = _resolve_full_loop_context(batch)
    if ctx.keyframe is not None or ctx.is_ref2va:
        raise ValueError("Latent continuation cannot consume external condition rows")
    sigmas_v = [float(v) for v in ctx.sigmas["video"]]
    sigmas_a = [float(v) for v in ctx.sigmas["audio"]]
    if (
        len(sigmas_v) != 5
        or len(sigmas_a) != 5
        or sigmas_v[0] != 1
        or sigmas_a[0] != 1
        or sigmas_v[-1] != 0
        or sigmas_a[-1] != 0
    ):
        raise ValueError(
            "Latent continuation requires the verified four-update AV schedule"
        )
    windows = plan_continuation_windows(
        plan.shape["frame_count"], server_args.minimax_h3_chunk_count
    )
    if ctx.audio_t != _audio_t(
        windows[-1].stop
    ) or ctx.latent_t != minimax_h3_video_latent_t(windows[-1].stop):
        raise ValueError(
            "Prepared AV grid differs from cumulative continuation coverage"
        )
    device = current_platform.get_local_torch_device()
    frame_rows = (ctx.latent_h // 2) * (ctx.latent_w // 2)
    noise_v = ctx.state["initial_video_rows"].reshape(ctx.latent_t, frame_rows, 96)
    noise_a = ctx.state["initial_audio_rows"].reshape(2, ctx.audio_t, 32)
    clean_v = torch.empty(noise_v.shape, dtype=torch.float32, device=device)
    clean_a = torch.empty(noise_a.shape, dtype=torch.float32, device=device)
    committed_v = committed_a = 0
    emb = ctx.embeddings["positive"]
    receipts = []
    stage._maybe_enable_cache_dit_and_torch_compile(4, batch)
    transformer = stage._begin_dit_use(False, batch)
    try:
        model = _resolve_denoise_model(
            transformer,
            device,
            placement_managed=stage._component_residency_manager is not None,
        )
        if (
            getattr(model, "hyperflow", None) is not None
            or model.final_layer._pdd_heads is not None
        ):
            raise ValueError("Latent continuation does not support HyperFlow or PDD")
        if any(
            not isinstance(layer.quant_method, UnquantizedLinearMethod)
            or layer.params_dtype not in (torch.bfloat16, torch.float32)
            for layer in model.modules()
            if isinstance(layer, LinearBase)
        ):
            raise ValueError("Latent continuation requires native BF16/FP32 linears")
        for index, window in enumerate(windows):
            frames = window.stop - window.start
            vt = minimax_h3_video_latent_t(frames)
            a0, a1 = _audio_t(window.start), _audio_t(window.stop)
            overlap_v = (
                minimax_h3_video_latent_t(window.overlap) if window.overlap else 0
            )
            overlap_a = _audio_t(window.start + window.overlap) - a0
            v0 = committed_v - overlap_v
            if a0 + overlap_a != committed_a or v0 < 0:
                raise ValueError(
                    "Continuation guide does not meet the committed AV frontier"
                )
            geometry = dict(
                text_len=int(emb["text_len"]),
                latent_t=vt,
                latent_h=ctx.latent_h,
                latent_w=ctx.latent_w,
                audio_t=a1 - a0,
            )
            guide_v = guide_a = None
            if index == 0:
                packed = minimax_h3_packed_sequence(
                    **geometry, include_keyframe_cond=False
                )
            else:
                guide_v = clean_v[v0:committed_v].reshape(-1, 96)
                guide_a = clean_a[:, a0:committed_a].reshape(-1, 32)
                packed = minimax_h3_packed_sequence_ref2va_blocks(
                    **geometry,
                    ref_blocks=[
                        dict(
                            kind="latent_guide",
                            latent_t=overlap_v,
                            latent_h=ctx.latent_h,
                            latent_w=ctx.latent_w,
                            ref_audio_t=overlap_a,
                        )
                    ],
                    temporal_offset=window.start * (40.0 / 24.0),
                )
            tags = packed["token_tags"]
            tags[packed["text_pos"].view(-1)] = (
                emb["text_token_tags"].view(-1).to(torch.long)
            )
            positive = MiniMaxH3DenoiseBranch(
                packed=packed,
                text_embeddings=emb["hidden_states"],
                token_tags=tags,
                device=device,
            )
            _precompute_refined_prompt_embeds(
                model, positive, device=device, shared_conditioning=emb
            )
            _precompute_rope_cache(model, positive, device=device)
            initial_v = noise_v[v0 : v0 + vt].reshape(-1, 96).to(device)
            initial_a = noise_a[:, a0:a1].reshape(-1, 32).to(device)
            if guide_v is not None:
                initial_v = torch.cat((guide_v, initial_v))
                initial_a = torch.cat((guide_a, initial_a))
            updates = evaluations = 0

            def forward(model, kwargs, step):
                nonlocal evaluations
                stage.check_cancelled(batch)
                output = stage._forward_dit(
                    model,
                    kwargs,
                    step,
                    batch=batch,
                    num_steps=4,
                )
                evaluations += 1
                return output

            def on_step(_step, _video, _audio):
                nonlocal updates
                updates += 1
                stage.check_cancelled(batch)
                stage.step_profile()

            video, audio = minimax_h3_denoise_loop(
                model=model,
                model_forward=forward,
                positive=positive,
                initial_video_rows=initial_v,
                initial_audio_rows=initial_a,
                keyframe_cond_rows=guide_v,
                audio_ref_rows=guide_a,
                sigmas_video=sigmas_v,
                sigmas_audio=sigmas_a,
                device=device,
                imgvid_cond_noise_aug_for_inference=1.0,
                audio_cond_noise_aug_for_inference=1.0,
                on_step=on_step,
                step_profiler=partial(stage._profile_denoising_step, batch=batch),
            )
            target_v = video[positive.video_target_slice].reshape(vt, frame_rows, 96)
            target_a = audio[positive.audio_target_slice].reshape(2, a1 - a0, 32)
            clean_v[committed_v : v0 + vt].copy_(target_v[overlap_v:])
            clean_a[:, committed_a:a1].copy_(target_a[:, overlap_a:])
            committed_v, committed_a = v0 + vt, a1
            receipt = dict(
                chunk=index,
                frames=[window.start, window.stop],
                audio_grid=[a0, a1],
                guide_video_t=overlap_v,
                guide_audio_t=overlap_a,
                media_origin=float(emb["text_len"]) + window.start * (40.0 / 24.0),
                committed_video_t=committed_v,
                committed_audio_t=committed_a,
                scheduler_updates=updates,
                dit_evaluations=evaluations,
            )
            receipts.append(receipt)
            # Release this packed workspace before allocating the next one.
            del positive, initial_v, initial_a, video, audio, target_v, target_a
        if (committed_v, committed_a) != (ctx.latent_t, ctx.audio_t):
            raise RuntimeError("Latent continuation produced incomplete AV coverage")
        batch.latents = minimax_h3_unpatchify_video_tokens(
            clean_v.reshape(-1, 96),
            latent_shape=[ctx.latent_t, ctx.latent_h // 2, ctx.latent_w // 2, 24],
            patch_size=[1, 2, 2],
        )
        batch.audio_latents = minimax_h3_unpack_audio_tokens(
            clean_a.reshape(-1, 32),
            audio_t=ctx.audio_t * 2,
            audio_channel=2,
        )
        batch.extra["minimax_h3_continuation_receipt"] = receipts
        logger.info(
            "H3 denoise execution request=%s rank=%d scheduler_updates=%d dit_evaluations=%d",
            batch.request_id,
            get_world_rank(),
            sum(r["scheduler_updates"] for r in receipts),
            sum(r["dit_evaluations"] for r in receipts),
            main_process_only=False,
            local_main_process_only=False,
        )
    finally:
        stage._finish_active_component_use()
