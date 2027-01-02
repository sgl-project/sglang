# SPDX-License-Identifier: Apache-2.0
"""MiniMax H3 full denoise loops.

Video (cfg-distilled): per step, the positive presentation is forwarded exactly
once. Video and audio target rows chain through the Euler-eta0 update while
visual and audio condition rows stay pinned to their noised step-0 anchors.

Image (t2i/edit, PDD checkpoints): one positive branch per step and a plain
Euler update on the target rows; see ``minimax_h3_image_denoise_loop``.
"""

from __future__ import annotations

import weakref
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import torch

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MINIMAX_H3_ADALN_MODALITY_NUM,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_ring_ctx,
    get_ulysses_ctx,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionMetadata,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    set_forward_context,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_adaln_cache import (
    _plan_key as _adaln_plan_key,
)

MINIMAX_H3_IMGVID_COND_TIMESTEP = 0.999
# ref2va audio reference anchor timestep
MINIMAX_H3_AUDIO_REF_COND_TIMESTEP = 1.0
# Packed row widths: video rows are [1,2,2]-patchified 24-channel latents
# (24 * 1 * 2 * 2 = 96); audio rows carry the 32-dim audio latent.
MINIMAX_H3_VIDEO_ROW_WIDTH = 96
MINIMAX_H3_AUDIO_ROW_WIDTH = 32
_MINIMAX_H3_SUBBLOCK_QUERY_BLOCK_SIZE = 64


def _minimax_h3_subblock_video_query_indices(
    packed: dict[str, torch.Tensor],
    text_video_token_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Return packed video rows plus any Qwen rows marked as video."""
    latent_video_pos = packed["video_pos"].view(-1).to(dtype=torch.long)
    if text_video_token_mask is None:
        return latent_video_pos
    text_pos = packed["text_pos"].view(-1).to(dtype=torch.long)
    text_video_token_mask = text_video_token_mask.view(-1).to(
        device=text_pos.device,
        dtype=torch.bool,
    )
    if text_video_token_mask.shape[0] != text_pos.shape[0]:
        raise ValueError(
            "text_video_token_mask must align with packed text rows "
            f"({text_pos.shape[0]}), got {text_video_token_mask.shape[0]}"
        )
    return torch.cat([text_pos[text_video_token_mask], latent_video_pos])


def _minimax_h3_subblock_sparse_query_block_mask(
    video_query_indices: torch.Tensor,
    *,
    used_len: int,
) -> torch.Tensor:
    """Return True for pure-video 64-row Q blocks and False otherwise."""
    if used_len < 0:
        raise ValueError(f"used_len must be non-negative, got {used_len}")
    if video_query_indices.ndim != 1:
        raise ValueError(
            f"video_query_indices must be rank 1, got {list(video_query_indices.shape)}"
        )
    video_query_indices = video_query_indices.to(dtype=torch.long)
    if video_query_indices.numel():
        first = int(video_query_indices.min())
        last = int(video_query_indices.max())
        if first < 0 or last >= used_len:
            raise ValueError(
                "video_query_indices must be first-segment-relative and in "
                f"[0, {used_len}), got min={first}, max={last}"
            )
        if torch.unique(video_query_indices).numel() != video_query_indices.numel():
            raise ValueError("video_query_indices must not contain duplicates")
    block_size = _MINIMAX_H3_SUBBLOCK_QUERY_BLOCK_SIZE
    num_query_blocks = -(-used_len // block_size)
    video_rows_per_block = torch.bincount(
        torch.div(video_query_indices, block_size, rounding_mode="floor"),
        minlength=num_query_blocks,
    )
    block_ids = torch.arange(
        num_query_blocks, device=video_query_indices.device, dtype=torch.long
    )
    real_rows_per_block = (used_len - block_ids * block_size).clamp(
        min=0, max=block_size
    )
    # BSA is block-granular. Only blocks whose real rows are all video may use
    # the sparse budget; mixed boundary blocks stay dense so their non-video
    # rows retain exact attention in the single heterogeneous BSA call.
    return video_rows_per_block == real_rows_per_block


@torch.inference_mode()
def _minimax_h3_update_target_rows_(
    state: torch.Tensor,
    velocity: torch.Tensor,
    *,
    sigma_t: torch.Tensor,
    sigma_curr: float,
    sigma_ratio: torch.Tensor,
    one_minus_sigma_ratio: torch.Tensor,
    denoised_scratch: torch.Tensor,
) -> None:
    torch.mul(sigma_t, velocity, out=denoised_scratch)
    torch.add(state, denoised_scratch, out=denoised_scratch)
    if sigma_curr == 0.0:
        return
    torch.mul(one_minus_sigma_ratio, denoised_scratch, out=velocity)
    torch.mul(sigma_ratio, state, out=state)
    torch.add(state, velocity, out=state)


@torch.inference_mode()
def _minimax_h3_renoise_target_rows_(
    state: torch.Tensor,
    velocity: torch.Tensor,
    *,
    sigma: float,
    sigma_next: float,
    generator: torch.Generator,
) -> None:
    """Few-step re-noising update, in place and in fp32.

    ``x0 = x + sigma * v`` from the grid sigma, then
    ``x_next = (1 - sigma_next) * x0 + sigma_next * noise`` with fresh noise.
    The terminal ``sigma_next == 0`` returns ``x0`` and draws nothing.
    """
    # Keep the release's separate FP32 multiply/add rounding.
    state.copy_(state + sigma * velocity)
    if sigma_next == 0.0:
        return
    noise = torch.randn(
        state.shape, generator=generator, device=state.device, dtype=torch.float32
    )
    state.mul_(1.0 - sigma_next).add_(sigma_next * noise)


def _build_local_embedding_layout(
    *,
    seq_len: int,
    text_pos: torch.Tensor,
    img_pos: torch.Tensor,
    audio_pos: torch.Tensor,
    world_size: int,
    rank: int,
    device: torch.device,
) -> dict[str, torch.Tensor | int]:
    if seq_len % world_size:
        raise ValueError(
            f"packed seq_len {seq_len} not divisible by the combined "
            f"sequence-parallel world size {world_size}"
        )
    local_seq_len = seq_len // world_size
    row_start = rank * local_seq_len
    row_stop = row_start + local_seq_len

    def local_ids(pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        source_ids = torch.nonzero(
            (pos >= row_start) & (pos < row_stop),
            as_tuple=False,
        ).view(-1)
        return source_ids.to(device), pos.index_select(0, source_ids).to(device)

    text_source_start = min(row_start, int(text_pos.shape[0]))
    text_source_stop = min(row_stop, int(text_pos.shape[0]))
    _, img_global_ids = local_ids(img_pos)
    _, audio_global_ids = local_ids(audio_pos)
    return {
        "text_source_start": text_source_start,
        "text_source_stop": text_source_stop,
        "img_global_ids": img_global_ids,
        "img_row_ids": img_global_ids - row_start,
        "audio_global_ids": audio_global_ids,
        "audio_row_ids": audio_global_ids - row_start,
    }


def _contiguous_span_host(pos_host: torch.Tensor) -> tuple[int, int] | None:
    n = int(pos_host.numel())
    if n == 0:
        return (0, 0)
    start = int(pos_host[0].item())
    stop = int(pos_host[-1].item()) + 1
    if stop - start == n and torch.equal(
        pos_host, torch.arange(start, stop, dtype=pos_host.dtype)
    ):
        return (start, stop)
    return None


def _build_modality_sp_plan(
    *,
    pos_host: torch.Tensor,
    local_seq_len: int,
    world_size: int,
    rank: int,
    device: torch.device,
) -> dict[str, Any]:
    """Precompute per-SP-rank valid row indices and gather/restore plan on CPU."""
    pos_host = pos_host.view(-1).to(dtype=torch.long)
    total = int(pos_host.numel())
    global_slice = _contiguous_span_host(pos_host)
    if total == 0:
        return {
            "total": 0,
            "global_slice": (0, 0),
            "single_owner": None,
            "per_rank_counts": (0,) * world_size,
            "max_rows": 0,
        }
    per_rank_local: list[torch.Tensor] = []
    per_rank_out: list[torch.Tensor] = []
    per_rank_counts: list[int] = []
    owners: list[int] = []
    for r in range(world_size):
        rs = r * local_seq_len
        re = rs + local_seq_len
        oi = torch.nonzero((pos_host >= rs) & (pos_host < re), as_tuple=False).view(-1)
        li = pos_host.index_select(0, oi) - rs
        cnt = int(oi.numel())
        per_rank_local.append(li)
        per_rank_out.append(oi)
        per_rank_counts.append(cnt)
        if cnt:
            owners.append(r)

    my_li_host = per_rank_local[rank]
    my_local_slice = _contiguous_span_host(my_li_host)
    out_order_host = torch.cat(per_rank_out, dim=0)
    is_identity_order = torch.equal(
        out_order_host, torch.arange(total, dtype=torch.long)
    )
    single_owner = owners[0] if len(owners) == 1 else None
    plan: dict[str, Any] = {
        "total": total,
        "global_slice": global_slice,
        "single_owner": single_owner,
        "per_rank_counts": tuple(per_rank_counts),
        "max_rows": max(per_rank_counts),
        "my_count": per_rank_counts[rank],
        "my_local_slice": my_local_slice,
        "my_local_idx": None if my_local_slice is not None else my_li_host.to(device),
        "is_identity_order": is_identity_order,
        "out_order": None if is_identity_order else out_order_host.to(device),
    }
    return plan


def _build_local_logits_layout(
    *,
    seq_len: int,
    infer_out_pos: torch.Tensor,
    audio_pos: torch.Tensor,
    world_size: int,
    rank: int,
    device: torch.device,
) -> dict[str, Any] | None:
    if world_size <= 1:
        return None
    if seq_len % world_size:
        raise ValueError(
            f"packed seq_len {seq_len} not divisible by the combined "
            f"sequence-parallel world size {world_size}"
        )
    local_seq_len = seq_len // world_size
    video_plan = _build_modality_sp_plan(
        pos_host=infer_out_pos,
        local_seq_len=local_seq_len,
        world_size=world_size,
        rank=rank,
        device=device,
    )
    audio_plan = _build_modality_sp_plan(
        pos_host=audio_pos,
        local_seq_len=local_seq_len,
        world_size=world_size,
        rank=rank,
        device=device,
    )
    # Only pack video rows before all_gather when dead rows are both large
    # enough in absolute size (>= 16K saved rows, >= 6 MiB in FP32) and >25% of
    # the sequence; otherwise direct all_gather on contiguous video_logits avoids
    # pack copy overhead while still skipping all audio columns and dead audio rows.
    saved_video_rows = seq_len - world_size * video_plan["max_rows"]
    video_plan["pack_before_gather"] = (
        video_plan["total"] > 0
        and video_plan["single_owner"] is None
        and saved_video_rows >= 16384
        and world_size * video_plan["max_rows"] * 100 < seq_len * 75
    )
    return {
        "seq_len": seq_len,
        "world_size": world_size,
        "rank": rank,
        "video": video_plan,
        "audio": audio_plan,
    }


class _StepTimesteps(NamedTuple):
    unique: torch.Tensor
    inverse_indices: torch.Tensor
    block_combined_indices: torch.Tensor
    fp32_bits: tuple[int, ...]


def _contiguous_index_runs(
    indices_cpu: torch.Tensor, *, max_runs: int = 8
) -> tuple[tuple[int, int, int], ...] | None:
    """Compress a 1D CPU integer index tensor into (start, stop, value) runs.

    Returns ``None`` if the sequence is empty or splits into more than
    ``max_runs`` contiguous segments so callers can fall back to index_select.
    """
    n = int(indices_cpu.numel())
    if n == 0:
        return None
    flat = indices_cpu.view(-1)
    if n == 1:
        return ((0, 1, int(flat[0].item())),)
    changes = torch.nonzero(flat[1:] != flat[:-1], as_tuple=False).view(-1)
    if int(changes.numel()) + 1 > max_runs:
        return None
    boundaries = [0, *(int(pos) + 1 for pos in changes.tolist()), n]
    return tuple(
        (start, stop, int(flat[start].item()))
        for start, stop in zip(boundaries[:-1], boundaries[1:])
    )


class MiniMaxH3DenoiseBranch:
    """Static per-branch state: packed layout + fixed forward kwargs.

    `packed` is a minimax_h3_packed_sequence(...) result (or equivalent layout
    dict); `text_embeddings` is the branch's [text_len, 5120] hidden states;
    `token_tags` must already carry any fl2va vision-span overrides, and
    `video_query_indices` explicitly identifies the only rows eligible for
    SubBlock sparsity.
    """

    def __init__(
        self,
        *,
        packed: dict[str, Any],
        text_embeddings: torch.Tensor,
        token_tags: torch.Tensor,
        device: torch.device,
        video_query_indices: torch.Tensor | None = None,
        include_condition_rows: bool = False,
    ) -> None:
        seq_len = int(packed["seq_len"])
        self.seq_len = seq_len
        self.img_pos = packed["img_pos"].view(-1).to(torch.long)
        self.audio_pos = packed["audio_pos"].view(-1).to(torch.long)
        self.update_mask = packed["update_mask"].view(-1).to(torch.bool)
        # ref2va: audio_pos may include reference-audio anchor rows
        # (audio_update_mask False); absent means all rows are targets.
        if "audio_update_mask" in packed:
            self.audio_update_mask = packed["audio_update_mask"].view(-1).to(torch.bool)
        else:
            self.audio_update_mask = torch.ones(
                self.audio_pos.shape[0], dtype=torch.bool
            )
        # Packed H3 layouts place reference rows before the generated suffix
        # for both modalities. Keep the suffix boundary once so the denoise
        # hot path can update contiguous views instead of gathering and
        # scattering the same static index tensors on every step.
        self.video_target_start = int((~self.update_mask).sum())
        self.audio_target_start = int((~self.audio_update_mask).sum())
        self.video_target_slice = slice(self.video_target_start, None)
        self.audio_target_slice = slice(self.audio_target_start, None)
        text_pos = packed["text_pos"].view(-1).to(torch.long)
        text_len = int(text_pos.shape[0])
        if list(text_embeddings.shape)[0] != text_len:
            raise ValueError(
                f"text_embeddings rows {list(text_embeddings.shape)} != "
                f"packed text_len {text_len}"
            )
        if int(token_tags.view(-1).shape[0]) != seq_len:
            raise ValueError(
                f"token_tags length {int(token_tags.view(-1).shape[0])} != "
                f"seq_len {seq_len}"
            )
        cu = packed["cu_seqlens"].to(torch.int32)
        self.img_pos_dev = self.img_pos.to(device)
        self.audio_pos_dev = self.audio_pos.to(device)
        self.update_mask_dev = self.update_mask.to(device)
        self.audio_update_mask_dev = self.audio_update_mask.to(device)
        # Resolve the remaining step-static packed-sequence and anchor row
        # sets once, keeping nonzero-driven work out of the hot loop.
        self.img_cond_seq_idx_host = self.img_pos[~self.update_mask]
        self.audio_target_seq_idx_host = self.audio_pos[self.audio_update_mask]
        self.audio_ref_seq_idx_host = self.audio_pos[~self.audio_update_mask]
        self.img_cond_seq_idx = self.img_pos_dev[~self.update_mask_dev]
        img_target_pos = self.img_pos[self.update_mask]
        self.img_target_seq_idx = img_target_pos.to(device)
        # Image editing masks reference rows after gathering; video only returns targets.
        if include_condition_rows:
            infer_out_pos, infer_out_pos_dev = self.img_pos, self.img_pos_dev
        else:
            infer_out_pos, infer_out_pos_dev = img_target_pos, self.img_target_seq_idx
        self.audio_target_seq_idx = self.audio_pos_dev[self.audio_update_mask_dev]
        self.audio_ref_seq_idx = self.audio_pos_dev[~self.audio_update_mask_dev]
        self.cond_row_idx = torch.nonzero(~self.update_mask_dev).view(-1)
        self.audio_ref_row_idx = torch.nonzero(~self.audio_update_mask_dev).view(-1)
        # rows that keep the video timestep each step: text, padding, and
        # video target rows — everything the three overwrite sets do not cover
        self.n_video_timestep_rows = (
            seq_len
            - int(self.img_cond_seq_idx.numel())
            - int(self.audio_target_seq_idx.numel())
            - int(self.audio_ref_seq_idx.numel())
        )
        # persistent packed-row buffers; every img/audio position is fully
        # rewritten by index_copy_ on the first forward_kwargs() call, then
        # only the target-row subset each step after (condition/reference
        # rows never change post-priming -- see forward_kwargs).
        self._x_buffer_primed = False
        self.x_buffer = torch.zeros(
            1, seq_len, MINIMAX_H3_VIDEO_ROW_WIDTH, dtype=torch.float32, device=device
        )
        self.audio_x_buffer = torch.zeros(
            1, seq_len, MINIMAX_H3_AUDIO_ROW_WIDTH, dtype=torch.float32, device=device
        )
        text_pos_dev = text_pos.to(device)
        ulysses_world_size, ulysses_rank = get_ulysses_ctx()
        ring_world_size, ring_rank = get_ring_ctx()
        # Combined SP-local rank/world size: the group coordinator lays out
        # ring as the outer (slower-varying) dimension and Ulysses as the
        # inner one (see set_seq_parallel_pg_by_sp_groups), so this matches
        # minimax_h3.py's row_start = ring_rank*ring_chunk_len +
        # ulysses_rank*local_seq_len exactly -- `_build_local_embedding_layout`
        # below needs the same combined rank, not just the Ulysses component.
        sp_world_size = ulysses_world_size * ring_world_size
        sp_rank = ring_rank * ulysses_world_size + ulysses_rank
        token_tags_host = token_tags.view(-1).to(dtype=torch.long)
        subblock_sparse_query_block_mask = (
            _minimax_h3_subblock_sparse_query_block_mask(
                video_query_indices.view(-1).to(dtype=torch.long),
                used_len=int(cu[1]),
            ).to(device)
            if video_query_indices is not None
            else None
        )
        local_seq_len = seq_len // sp_world_size
        local_row_start = sp_rank * local_seq_len
        local_row_stop = local_row_start + local_seq_len
        self.local_row_slice = slice(local_row_start, local_row_stop)
        self.block_token_tags_host = token_tags_host[
            local_row_start:local_row_stop
        ].clamp(min=0)
        self.block_token_tags = self.block_token_tags_host.to(device)
        self._block_combined_runs_by_id: dict[
            int,
            tuple[
                weakref.ReferenceType[torch.Tensor],
                tuple[tuple[int, int, int], ...] | None,
            ],
        ] = {}
        self.static_kwargs: dict[str, Any] = {
            # Cast the fp64 position grid on the host. MiniMaxH3Rope casts it to
            # fp32 as its first op anyway, so the values are identical; doing the
            # cast on CPU also avoids platforms that cannot execute fp64 on
            # device (e.g. Iluvatar CoreX returns zeros for device fp64).
            "img_position_ids": packed["img_position_ids"][None]
            .to(torch.float32)
            .to(device),
            "update_mask": self.update_mask_dev,
            "block_token_tags": self.block_token_tags,
            "skip_mask_out_condition": not include_condition_rows,
            "prompt_embeds": text_embeddings.to(device),
            "img_pos_info": {"position_ids": self.img_pos_dev},
            "audio_pos_info": {"position_ids": self.audio_pos_dev},
            "text_pos_info": {"position_ids": text_pos_dev},
            "img_pos_for_infer_output_info": {"position_ids": infer_out_pos_dev},
            "local_embedding_layout": _build_local_embedding_layout(
                seq_len=seq_len,
                text_pos=text_pos,
                img_pos=self.img_pos,
                audio_pos=self.audio_pos,
                world_size=sp_world_size,
                rank=sp_rank,
                device=device,
            ),
            "local_logits_layout": _build_local_logits_layout(
                seq_len=seq_len,
                infer_out_pos=infer_out_pos,
                audio_pos=self.audio_pos,
                world_size=sp_world_size,
                rank=sp_rank,
                device=device,
            ),
            "packed_seq_params": {
                "cu_seqlens_q": cu.to(device),
                "cu_seqlens_q_host": tuple(int(value) for value in cu.tolist()),
                "max_seqlen_q": int(cu[1]),
                # Host metadata describes the global sequence reconstructed
                # by Ulysses, not this rank's token shard. Keep text length
                # for layout provenance; MindIE's video_spans mode uses
                # txt_len=0 and treats everything outside spans as dense.
                "txt_len": text_len,
                "video_spans": packed.get("video_spans"),
            },
            "refiner_packed_seq_params": {
                "cu_seqlens_q": torch.tensor(
                    [0, text_len, text_len], dtype=torch.int32, device=device
                ),
                "cu_seqlens_q_host": (0, text_len, text_len),
                "max_seqlen_q": text_len,
            },
        }
        if subblock_sparse_query_block_mask is not None:
            self.static_kwargs["subblock_sparse_query_block_mask"] = (
                subblock_sparse_query_block_mask
            )

    def forward_kwargs(
        self,
        *,
        video_rows: torch.Tensor,
        audio_rows: torch.Tensor,
        step_timesteps: _StepTimesteps,
        adaln_slot: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        x = self.x_buffer
        audio_x = self.audio_x_buffer
        if not self._x_buffer_primed:
            # First step: condition/reference rows have just been pinned into
            # video_rows/audio_rows (see minimax_h3_denoise_loop) and never
            # change again, so this is the only step that needs the full
            # img/audio extent written into the persistent buffers.
            x[0].index_copy_(0, self.img_pos_dev, video_rows)
            audio_x[0].index_copy_(0, self.audio_pos_dev, audio_rows)
            self._x_buffer_primed = True
        else:
            # Later steps: only the target-row subset changed since the
            # buffers were primed; rewriting condition/reference rows again
            # would just copy the same bytes already sitting there.
            x[0].index_copy_(
                0, self.img_target_seq_idx, video_rows[self.video_target_slice]
            )
            audio_x[0].index_copy_(
                0, self.audio_target_seq_idx, audio_rows[self.audio_target_slice]
            )
        kwargs = {
            **self.static_kwargs,
            "x": x,
            "audio_x": audio_x,
            "unique_timesteps": step_timesteps.unique,
            "adaln_timestep_bits": step_timesteps.fp32_bits,
            "inverse_indices": step_timesteps.inverse_indices,
            "block_combined_indices": step_timesteps.block_combined_indices,
        }
        block_combined_indices = step_timesteps.block_combined_indices
        cached_runs = self._block_combined_runs_by_id.get(id(block_combined_indices))
        block_combined_runs = (
            cached_runs[1]
            if cached_runs is not None and cached_runs[0]() is block_combined_indices
            else None
        )
        if block_combined_runs is not None:
            kwargs["block_combined_runs"] = block_combined_runs
        if adaln_slot is not None:
            # Device scalar, never a Python int: an int would key one breakable
            # CUDA graph per slot value and go stale when LRU reuses the slot.
            kwargs["adaln_cache_slot"] = adaln_slot
        return kwargs

    def _expand_step_timesteps(
        self,
        *,
        t_video: float,
        t_audio: float,
        imgvid_cond_timestep: float,
        audio_ref_cond_timestep: float,
        inverse_indices_by_pattern: dict[tuple[int, ...], torch.Tensor],
        block_combined_by_pattern: dict[tuple[int, ...], torch.Tensor],
    ) -> _StepTimesteps:
        """Build step-local timestep and AdaLN index tensors.

        Packed-sequence timestep semantics: non-media rows (text and padding)
        inherit the current video timestep, condition rows pin their noise-aug
        timesteps. The row->timestep layout is step-static, so instead of
        materializing the full timestep tensor and paying a device-syncing
        torch.unique per step, the at-most-four candidate values are deduped
        in fp32 on the host — torch.unique on the candidate tensor keeps exact
        fp32 collision semantics — and inverse indices are index_fill'ed from
        the static position sets.
        """
        candidates: list[float] = []
        fill_groups: list[tuple[torch.Tensor, int]] = []
        fill_groups_host: list[tuple[torch.Tensor, int]] = []
        base_slot = -1
        if self.n_video_timestep_rows > 0:
            base_slot = len(candidates)
            candidates.append(float(t_video))
        for seq_idx, seq_idx_host, value in (
            (self.img_cond_seq_idx, self.img_cond_seq_idx_host, imgvid_cond_timestep),
            (self.audio_target_seq_idx, self.audio_target_seq_idx_host, t_audio),
            (
                self.audio_ref_seq_idx,
                self.audio_ref_seq_idx_host,
                audio_ref_cond_timestep,
            ),
        ):
            if seq_idx.numel() > 0:
                slot = len(candidates)
                fill_groups.append((seq_idx, slot))
                fill_groups_host.append((seq_idx_host, slot))
                candidates.append(float(value))
        unique_cpu, slot_to_unique = torch.unique(
            torch.tensor(candidates, dtype=torch.float32, device="cpu"),
            sorted=True,
            return_inverse=True,
        )
        device = self.img_pos_dev.device
        base_index = int(slot_to_unique[base_slot]) if base_slot >= 0 else 0
        pattern = tuple(slot_to_unique.tolist())
        inverse_indices = inverse_indices_by_pattern.get(pattern)
        if inverse_indices is None:
            inverse_indices = torch.full(
                (self.seq_len,), base_index, dtype=torch.long, device=device
            )
            for seq_idx, slot in fill_groups:
                inverse_indices.index_fill_(0, seq_idx, int(slot_to_unique[slot]))
            inverse_indices_by_pattern[pattern] = inverse_indices
        block_combined = block_combined_by_pattern.get(pattern)
        if block_combined is None:
            block_combined = torch.add(
                self.block_token_tags,
                inverse_indices[self.local_row_slice],
                alpha=MINIMAX_H3_ADALN_MODALITY_NUM,
            )
            block_combined_by_pattern[pattern] = block_combined
            if device.type == "npu":
                inverse_host = torch.full((self.seq_len,), base_index, dtype=torch.long)
                for seq_idx_host, slot in fill_groups_host:
                    inverse_host.index_fill_(0, seq_idx_host, int(slot_to_unique[slot]))
                combined_host = torch.add(
                    self.block_token_tags_host,
                    inverse_host[self.local_row_slice],
                    alpha=MINIMAX_H3_ADALN_MODALITY_NUM,
                )
                self._block_combined_runs_by_id[id(block_combined)] = (
                    weakref.ref(block_combined),
                    _contiguous_index_runs(combined_host),
                )
        return _StepTimesteps(
            unique_cpu.to(device),
            inverse_indices,
            block_combined,
            tuple(unique_cpu.view(torch.int32).tolist()),
        )

    def prepare_timestep_plan(
        self,
        *,
        video_timesteps: list[float],
        audio_timesteps: list[float],
        imgvid_cond_noise_aug: float,
        audio_ref_cond_noise_aug: float,
        # True: condition rows keep ``imgvid_cond_noise_aug`` on every step
        # instead of ``max(t, imgvid_cond_noise_aug)``.
        pin_imgvid_cond: bool = False,
    ) -> list[_StepTimesteps]:
        """Stage every step's packed timestep state before denoising."""
        if len(video_timesteps) != len(audio_timesteps):
            raise ValueError("video/audio timestep plans must have equal length")
        self._block_combined_runs_by_id.clear()
        inverse_indices_by_pattern: dict[tuple[int, ...], torch.Tensor] = {}
        block_combined_by_pattern: dict[tuple[int, ...], torch.Tensor] = {}
        return [
            self._expand_step_timesteps(
                t_video=t_video,
                t_audio=t_audio,
                imgvid_cond_timestep=imgvid_cond_noise_aug
                if pin_imgvid_cond
                else max(t_video, imgvid_cond_noise_aug),
                audio_ref_cond_timestep=max(t_audio, audio_ref_cond_noise_aug),
                inverse_indices_by_pattern=inverse_indices_by_pattern,
                block_combined_by_pattern=block_combined_by_pattern,
            )
            for t_video, t_audio in zip(video_timesteps, audio_timesteps)
        ]


def minimax_h3_denoise_loop(
    *,
    model: Any,
    model_forward: (
        Callable[[Any, dict[str, Any], int], tuple[torch.Tensor, torch.Tensor]] | None
    ) = None,
    positive: MiniMaxH3DenoiseBranch,
    initial_video_rows: torch.Tensor,
    initial_audio_rows: torch.Tensor,
    keyframe_cond_rows: torch.Tensor | None,
    audio_ref_rows: torch.Tensor | None = None,
    sigmas_video: list[float],
    sigmas_audio: list[float],
    device: torch.device,
    imgvid_cond_noise_aug_for_inference: float = MINIMAX_H3_IMGVID_COND_TIMESTEP,
    audio_cond_noise_aug_for_inference: float = MINIMAX_H3_AUDIO_REF_COND_TIMESTEP,
    attn_metadata: AttentionMetadata | None = None,
    on_step: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None,
    step_profiler: Callable[[int], AbstractContextManager] | None = None,
    rollout_ctx=None,
    renoise_generator: torch.Generator | None = None,
    on_denoised: Callable[[int, torch.Tensor], None] | None = None,
    sampler: str = "euler",
    adaln_prewarm_sigmas_video: Sequence[float] | None = None,
    adaln_prewarm_sigmas_audio: Sequence[float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the full denoise loop; returns final (video_rows, audio_rows).

    ``initial_video_rows`` covers all image rows of the positive layout. For a
    conditional task, pass ``keyframe_cond_rows`` and/or ``audio_ref_rows`` to
    pin those rows across every step. The model's raw positive velocity is the
    update signal; MiniMax H3 only supports cfg-distilled checkpoints.
    ``model_forward`` is the native-stage hook for residency/BCG runners and
    receives the zero-based loop step; the default keeps this helper
    independently testable with a plain callable. ``renoise_generator``
    switches both modalities from the Euler blend to the few-step re-noising
    update, drawing each step's fresh noise from it, video rows first.
    ``on_denoised`` receives each step's video target rows of the denoised
    estimate (the updated rows where the update keeps no estimate), valid
    only until the next step.
    """
    if len(sigmas_video) != len(sigmas_audio):
        raise ValueError("video/audio sigma schedules must have equal length")
    if len(sigmas_video) < 2:
        raise ValueError("sigma schedules need at least 2 entries")
    if renoise_generator is not None and rollout_ctx is not None:
        raise ValueError("re-noising sampling does not support rollout")
    if sampler not in ("euler", "res_multistep"):
        raise ValueError("MiniMax H3 sampler must be euler or res_multistep")
    video_res = audio_res = None
    if sampler == "res_multistep":
        if renoise_generator is not None or rollout_ctx is not None:
            raise ValueError("RES sampling does not support re-noising or rollout")
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.sampling import (
            MiniMaxH3RESHistory,
        )

        video_res = MiniMaxH3RESHistory(sigmas_video)
        audio_res = MiniMaxH3RESHistory(sigmas_audio)
    n_cond = positive.video_target_start
    if keyframe_cond_rows is None:
        if n_cond != 0:
            raise ValueError(
                f"layout has {n_cond} cond rows but keyframe_cond_rows is None"
            )
    else:
        if int(keyframe_cond_rows.shape[0]) != n_cond:
            raise ValueError(
                f"keyframe_cond_rows {int(keyframe_cond_rows.shape[0])} != "
                f"layout cond rows {n_cond}"
            )
    video_rows = initial_video_rows.to(device=device, dtype=torch.float32, copy=True)
    audio_rows = initial_audio_rows.to(device=device, dtype=torch.float32, copy=True)
    if int(video_rows.shape[0]) != int(positive.img_pos.shape[0]):
        raise ValueError(
            f"initial video rows {int(video_rows.shape[0])} != positive layout "
            f"rows {int(positive.img_pos.shape[0])}"
        )
    if int(audio_rows.shape[0]) != int(positive.audio_pos.shape[0]):
        raise ValueError(
            f"initial audio rows {int(audio_rows.shape[0])} != positive layout "
            f"rows {int(positive.audio_pos.shape[0])}"
        )
    n_audio_ref = positive.audio_target_start
    if audio_ref_rows is None:
        if n_audio_ref != 0:
            raise ValueError(
                f"layout has {n_audio_ref} audio ref rows but audio_ref_rows is None"
            )
        audio_anchor = None
    else:
        if int(audio_ref_rows.shape[0]) != n_audio_ref:
            raise ValueError(
                f"audio_ref_rows {int(audio_ref_rows.shape[0])} != layout "
                f"audio ref rows {n_audio_ref}"
            )
        audio_anchor = audio_ref_rows.to(device=device, dtype=torch.float32)
    cond_anchor = (
        keyframe_cond_rows.to(device=device, dtype=torch.float32)
        if keyframe_cond_rows is not None
        else None
    )
    if cond_anchor is not None:
        video_rows.index_copy_(0, positive.cond_row_idx, cond_anchor)
    if audio_anchor is not None:
        audio_rows.index_copy_(0, positive.audio_ref_row_idx, audio_anchor)

    num_steps = len(sigmas_video) - 1
    video_target_slice = positive.video_target_slice
    audio_target_slice = positive.audio_target_slice
    video_timesteps = [1.0 - sigma for sigma in sigmas_video[:-1]]
    audio_timesteps = [1.0 - sigma for sigma in sigmas_audio[:-1]]
    # One H2D copy per schedule, preserving the previous Python-float
    # subtraction followed by fp32 conversion.
    video_step_t = torch.tensor(video_timesteps, dtype=torch.float32, device=device)
    audio_step_t = torch.tensor(audio_timesteps, dtype=torch.float32, device=device)
    timestep_plan = positive.prepare_timestep_plan(
        video_timesteps=video_timesteps,
        audio_timesteps=audio_timesteps,
        imgvid_cond_noise_aug=float(imgvid_cond_noise_aug_for_inference),
        audio_ref_cond_noise_aug=float(audio_cond_noise_aug_for_inference),
    )
    # Every step's timesteps are settled by now. Rebuilding AdaLN streams all
    # adaln_proj layers whatever is missing, so fill the whole request (or
    # during warmup, the full default serving schedule too) in one pass when it
    # fits the GPU slab, or chunk in windows of <= max_plans for longer
    # schedules so VRAM stays O(1) bounded.
    all_step_plans = [entry[0] for entry in timestep_plan]
    adaln_cache = getattr(model, "adaln_cache", None)
    online_cache = (
        adaln_cache
        if adaln_cache is not None and adaln_cache.weight_files is not None
        else None
    )
    chunk_plans = online_cache.max_plans if online_cache is not None else None
    adaln_plan_slots: torch.Tensor | None = None
    if (
        online_cache is not None
        and adaln_prewarm_sigmas_video is not None
        and adaln_prewarm_sigmas_audio is not None
        and len(adaln_prewarm_sigmas_video) == len(adaln_prewarm_sigmas_audio)
        and len(adaln_prewarm_sigmas_video) >= 2
    ):
        prewarm_plan = positive.prepare_timestep_plan(
            video_timesteps=[1.0 - float(s) for s in adaln_prewarm_sigmas_video[:-1]],
            audio_timesteps=[1.0 - float(s) for s in adaln_prewarm_sigmas_audio[:-1]],
            imgvid_cond_noise_aug=float(imgvid_cond_noise_aug_for_inference),
            audio_ref_cond_noise_aug=float(audio_cond_noise_aug_for_inference),
        )
        combined_plans = all_step_plans + [entry[0] for entry in prewarm_plan]
        if len({_adaln_plan_key(t) for t in combined_plans}) <= online_cache.max_plans:
            prepared_slots = model.prepare_adaln_plans(combined_plans)
            adaln_plan_slots = (
                None if prepared_slots is None else prepared_slots[:num_steps]
            )
    chunked_adaln = chunk_plans is not None and num_steps > chunk_plans
    if adaln_plan_slots is None and not chunked_adaln:
        adaln_plan_slots = model.prepare_adaln_plans(all_step_plans)
    chunk_slots: torch.Tensor | None = None

    # match the scheduler's device-fp32 math once, then reuse one denoised
    # scratch per modality instead of allocating intermediates every step
    video_sigmas = torch.tensor(sigmas_video, dtype=torch.float32, device=device)
    audio_sigmas = torch.tensor(sigmas_audio, dtype=torch.float32, device=device)
    video_sigma_ratios = video_sigmas[1:] / video_sigmas[:-1]
    audio_sigma_ratios = audio_sigmas[1:] / audio_sigmas[:-1]
    video_sigma_t = 1.0 - video_step_t
    audio_sigma_t = 1.0 - audio_step_t
    video_one_minus_sigma_ratios = 1.0 - video_sigma_ratios
    audio_one_minus_sigma_ratios = 1.0 - audio_sigma_ratios
    video_denoised_scratch = torch.empty_like(video_rows[video_target_slice])
    audio_denoised_scratch = torch.empty_like(audio_rows[audio_target_slice])
    if rollout_ctx is not None:
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.minimax_h3_rollout import (
            minimax_h3_rollout_update_video_target,
        )

        rollout_ctx.batch._h3_rollout_sigma_max = float(max(sigmas_video))
        video_target = video_rows[video_target_slice]
        rollout_ctx.collector.record_initial(video_target.detach().clone())
    for step in range(num_steps):
        if chunked_adaln:
            assert chunk_plans is not None
            chunk_offset = step % chunk_plans
            if chunk_offset == 0:
                chunk_slots = model.prepare_adaln_plans(
                    all_step_plans[step : step + chunk_plans]
                )
            step_adaln_slot = None if chunk_slots is None else chunk_slots[chunk_offset]
        else:
            step_adaln_slot = (
                None if adaln_plan_slots is None else adaln_plan_slots[step]
            )
        step_cm = step_profiler(step) if step_profiler is not None else nullcontext()
        with step_cm:
            s_v = sigmas_video[step]
            s_a = sigmas_audio[step]
            s_n_v = sigmas_video[step + 1]
            if rollout_ctx is not None:
                rollout_ctx.batch._rollout_loop_step_index = step

            fk = positive.forward_kwargs(
                video_rows=video_rows,
                audio_rows=audio_rows,
                step_timesteps=timestep_plan[step],
                adaln_slot=step_adaln_slot,
            )
            if attn_metadata is not None and hasattr(attn_metadata, "current_timestep"):
                attn_metadata.current_timestep = step
            if model_forward is None and attn_metadata is not None:
                forward_cm: AbstractContextManager = set_forward_context(
                    current_timestep=step,
                    attn_metadata=attn_metadata,
                )
            else:
                forward_cm = nullcontext()
            with forward_cm, torch.inference_mode():
                if model_forward is None:
                    v_video, v_audio = model(**fk)
                else:
                    v_video, v_audio = model_forward(model, fk, step)
                # The model outputs are inference tensors. Keep their disposable
                # fp32 velocity updates in the same context so ``out=velocity``
                # can reuse the output storage without an extra clone.
                mv_video_t = v_video.float()
                mv_audio_t = v_audio[audio_target_slice].float()

                video_target = video_rows[video_target_slice]
                video_res_updated = False
                if video_res is not None:
                    torch.mul(
                        video_sigma_t[step], mv_video_t, out=video_denoised_scratch
                    )
                    video_denoised_scratch.add_(video_target)
                    video_res_updated = video_res.update(
                        video_target, video_denoised_scratch, step
                    )
                if rollout_ctx is not None:
                    (
                        updated,
                        log_sum,
                        log_count,
                        rollout_ctx.noise_buffer,
                    ) = minimax_h3_rollout_update_video_target(
                        video_target,
                        mv_video_t,
                        sigma_curr=s_v,
                        sigma_next=s_n_v,
                        batch=rollout_ctx.batch,
                        generator=rollout_ctx.generator,
                        loop_step_index=step,
                        noise_buffer=rollout_ctx.noise_buffer,
                    )
                    video_target.copy_(updated)
                    rollout_ctx.collector.record_step(
                        video_target.detach().clone(),
                        log_sum,
                        log_count,
                    )
                elif renoise_generator is not None:
                    _minimax_h3_renoise_target_rows_(
                        video_target,
                        mv_video_t,
                        sigma=s_v,
                        sigma_next=s_n_v,
                        generator=renoise_generator,
                    )
                elif not video_res_updated:
                    _minimax_h3_update_target_rows_(
                        video_target,
                        mv_video_t,
                        sigma_t=video_sigma_t[step],
                        sigma_curr=s_v,
                        sigma_ratio=video_sigma_ratios[step],
                        one_minus_sigma_ratio=video_one_minus_sigma_ratios[step],
                        denoised_scratch=video_denoised_scratch,
                    )
                if on_denoised is not None:
                    on_denoised(
                        step,
                        video_target
                        if rollout_ctx is not None or renoise_generator is not None
                        else video_denoised_scratch,
                    )

                audio_target = audio_rows[audio_target_slice]
                audio_res_updated = False
                if audio_res is not None:
                    torch.mul(
                        audio_sigma_t[step], mv_audio_t, out=audio_denoised_scratch
                    )
                    audio_denoised_scratch.add_(audio_target)
                    audio_res_updated = audio_res.update(
                        audio_target, audio_denoised_scratch, step
                    )
                if renoise_generator is not None:
                    _minimax_h3_renoise_target_rows_(
                        audio_target,
                        mv_audio_t,
                        sigma=s_a,
                        sigma_next=sigmas_audio[step + 1],
                        generator=renoise_generator,
                    )
                elif not audio_res_updated:
                    _minimax_h3_update_target_rows_(
                        audio_target,
                        mv_audio_t,
                        sigma_t=audio_sigma_t[step],
                        sigma_curr=s_a,
                        sigma_ratio=audio_sigma_ratios[step],
                        one_minus_sigma_ratio=audio_one_minus_sigma_ratios[step],
                        denoised_scratch=audio_denoised_scratch,
                    )
            if on_step is not None:
                on_step(step, video_rows, audio_rows)

    return video_rows, audio_rows


@dataclass(frozen=True)
class PackedBranchInputs:
    """One image branch: packed layout, text states and tags, attention metadata."""

    packed: dict[str, Any]
    text_embeddings: torch.Tensor
    token_tags: torch.Tensor
    attn_metadata: AttentionMetadata | None = None


@torch.inference_mode()
def minimax_h3_image_denoise_loop(
    *,
    model: Any,
    model_forward: (
        Callable[[Any, dict[str, Any], int], tuple[torch.Tensor, torch.Tensor]] | None
    ) = None,
    positive: PackedBranchInputs,
    initial_video_rows: torch.Tensor,
    keyframe_cond_rows: torch.Tensor | None,
    sigmas: Sequence[float],
    device: torch.device,
    imgvid_cond_noise_aug_for_inference: float = MINIMAX_H3_IMGVID_COND_TIMESTEP,
    on_step: Callable[[int], None] | None = None,
    step_profiler: Callable[[int], AbstractContextManager] | None = None,
    prepare_branch: Callable[[MiniMaxH3DenoiseBranch], None] | None = None,
    adaln_sigmas: Sequence[float] | None = None,
    prewarm_both_tasks: bool = False,
) -> torch.Tensor:
    """Return fp32 image rows after ``len(sigmas) - 1`` positive-branch steps.

    Each step forwards the positive branch once and steps only the target
    rows, with the plain Euler update the PDD heads were distilled with:
    ``x + dt * v`` with the fp32 ``dt = sigma_k - sigma_{k+1}``. Reference rows
    are restored from their noised anchors on every step, and their
    conditioning timestep stays fixed at ``imgvid_cond_noise_aug_for_inference``.
    ``adaln_sigmas`` may extend this prefix to prewarm a whole grid when the
    cache can hold it; the extra plans do not add model forwards or Euler steps.
    ``prewarm_both_tasks`` also reserves the other image task's plans when
    both tasks are declared and the cache can hold both grids.
    """
    sigmas = [float(sigma) for sigma in sigmas]
    cond_t = float(imgvid_cond_noise_aug_for_inference)
    n_cond = int((~positive.packed["update_mask"]).sum())
    branch = MiniMaxH3DenoiseBranch(
        packed=positive.packed,
        text_embeddings=positive.text_embeddings,
        token_tags=positive.token_tags,
        device=device,
        include_condition_rows=n_cond > 0,
    )
    if prepare_branch is not None:
        prepare_branch(branch)
    video_rows = initial_video_rows.to(device=device, dtype=torch.float32, copy=True)
    anchors = None
    if keyframe_cond_rows is not None:
        anchors = keyframe_cond_rows.to(device=device, dtype=torch.float32, copy=True)
        video_rows[:n_cond].copy_(anchors)
    audio_rows = torch.empty(
        (0, MINIMAX_H3_AUDIO_ROW_WIDTH), device=device, dtype=torch.float32
    )
    num_steps = len(sigmas) - 1
    plan_sigmas = sigmas
    if adaln_sigmas is not None:
        adaln_sigmas = [float(sigma) for sigma in adaln_sigmas]
        if adaln_sigmas[: len(sigmas)] != sigmas:
            raise ValueError("AdaLN prewarm grid must extend the denoising prefix")
        cache = getattr(model, "adaln_cache", None)
        if cache is not None and cache.max_plans >= len(adaln_sigmas) - 1:
            # A checkpoint pass costs the same for one or all missing plans.
            # Prepare the whole grid while keeping the requested warmup work.
            plan_sigmas = adaln_sigmas
    timesteps = [1.0 - sigma for sigma in plan_sigmas[:-1]]
    plan = branch.prepare_timestep_plan(
        video_timesteps=timesteps,
        audio_timesteps=timesteps,
        imgvid_cond_noise_aug=cond_t,
        audio_ref_cond_noise_aug=1.0,
        pin_imgvid_cond=True,
    )
    plan_timesteps = [entry[0] for entry in plan]
    cache = getattr(model, "adaln_cache", None)
    if (
        prewarm_both_tasks
        and adaln_sigmas is not None
        and cache is not None
        and cache.max_plan_width >= 2
        and cache.max_plans >= 2 * (len(adaln_sigmas) - 1)
    ):
        # T2I has one timestep per plan; editing adds the fixed reference time.
        # Keep each plan's original M in F.linear while sharing a weight pass.
        plan_timesteps.extend(
            torch.unique(
                torch.tensor([t] if n_cond else [t, cond_t], dtype=torch.float32),
                sorted=True,
            ).to(device)
            for t in timesteps
        )
    slots = model.prepare_adaln_plans(plan_timesteps)
    sigma_values = torch.tensor(sigmas, dtype=torch.float32, device=device)
    sigma_deltas = sigma_values[:-1] - sigma_values[1:]

    for step in range(num_steps):
        if n_cond:
            video_rows[:n_cond].copy_(anchors)
        kwargs = branch.forward_kwargs(
            video_rows=video_rows,
            audio_rows=audio_rows,
            step_timesteps=plan[step],
            adaln_slot=None if slots is None else slots[step],
        )
        # The image loop forwards and returns every image row, references
        # included; the video helper forwards target rows only.
        kwargs["x"][0].index_copy_(0, branch.img_pos_dev, video_rows)
        metadata = positive.attn_metadata
        if metadata is not None:
            metadata.current_timestep = step
        step_cm = step_profiler(step) if step_profiler is not None else nullcontext()
        with step_cm:
            with set_forward_context(current_timestep=step, attn_metadata=metadata):
                video, _ = (
                    model(**kwargs)
                    if model_forward is None
                    else model_forward(model, kwargs, step)
                )
            target_rows = video_rows[n_cond:]
            target_rows.copy_(target_rows + sigma_deltas[step] * video[n_cond:].float())
        if on_step is not None:
            on_step(step)
    return video_rows


__all__ = [
    "MINIMAX_H3_AUDIO_REF_COND_TIMESTEP",
    "MINIMAX_H3_AUDIO_ROW_WIDTH",
    "MINIMAX_H3_IMGVID_COND_TIMESTEP",
    "MINIMAX_H3_VIDEO_ROW_WIDTH",
    "MiniMaxH3DenoiseBranch",
    "PackedBranchInputs",
    "minimax_h3_denoise_loop",
    "minimax_h3_image_denoise_loop",
]
