# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0
# ==============================================================================
"""MiniMax H3 breakable CUDA graph packed-prompt padding."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import torch

from sglang.multimodal_gen.runtime.breakable_cuda_graph import (
    prompt_padding as bcg_utils,
)


def align_packed_seq_len(media_rows: int, bucket: int, align: int) -> int:
    """Smallest multiple of ``align`` holding ``media_rows + bucket`` rows."""
    return ((media_rows + bucket + align - 1) // align) * align


@dataclass
class H3PackedPrompt:
    """Static inputs for one request branch; only step-varying kwargs are copied on replay."""

    bounds: tuple[int, ...]
    text_len: int
    capture_varlen: bool = False
    offsets: tuple[torch.Tensor, torch.Tensor] | None = None
    by_bucket: dict[int, dict] = field(default_factory=dict)
    source_psp: Any = None
    seq_bucket_align: int | None = None
    base_bounds: tuple[int, ...] = field(init=False)
    seq_buffers: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.base_bounds = self.bounds


live_packed_prompt: ContextVar[H3PackedPrompt | None] = ContextVar(
    "h3_live_packed_prompt", default=None
)


def is_minimax_h3_transformer(current_model: Any, call_kwargs: dict) -> bool:
    return (
        bcg_utils.transformer_class_name_matches(current_model, "minimaxh3")
        and "prompt_embeds" in call_kwargs
        and "packed_seq_params" in call_kwargs
        and "refiner_packed_seq_params" in call_kwargs
        and "text_pos_info" in call_kwargs
    )


def _position_ids(info: Any) -> torch.Tensor | None:
    if isinstance(info, dict):
        ids = info.get("position_ids")
    else:
        ids = getattr(info, "position_ids", None)
    return ids if torch.is_tensor(ids) else None


def _replace_position_ids(info: Any, ids: torch.Tensor) -> dict[str, Any]:
    if isinstance(info, dict):
        return {**info, "position_ids": ids}
    # H3 currently passes dictionaries. Avoid mutating an unknown request
    # object if an alternate frontend supplies one.
    return {"position_ids": ids}


def _single_sequence(psp, used: int, total: int) -> bool:
    if not isinstance(psp, dict):
        return False
    host = psp.get("cu_seqlens_q_host")
    cu = psp.get("cu_seqlens_q")
    return (
        isinstance(host, (tuple, list))
        and all(type(v) is int for v in host)
        and (
            tuple(host) == (0, used, total)
            or (used == total and tuple(host) == (0, used))
        )
        and torch.is_tensor(cu)
        and cu.ndim == 1
        and len(host) == cu.numel()
        and cu.dtype == torch.int32
        and type(psp.get("max_seqlen_q")) is int
        and psp["max_seqlen_q"] in (used, max(used, total - used))
    )


def supports_live_packed_bounds(call_kwargs: dict) -> bool:
    prompt = call_kwargs.get("prompt_embeds")
    text_pos = _position_ids(call_kwargs.get("text_pos_info"))
    img_pos = _position_ids(call_kwargs.get("img_pos_info"))
    audio_pos = _position_ids(call_kwargs.get("audio_pos_info"))
    x = call_kwargs.get("x")
    if (
        not torch.is_tensor(prompt)
        or prompt.dim() < 2
        or not torch.is_tensor(text_pos)
        or not torch.is_tensor(img_pos)
        or not torch.is_tensor(audio_pos)
        or not torch.is_tensor(x)
        or x.dim() != 3
    ):
        return False

    text_len = int(prompt.shape[0])
    # All used H3 rows are disjoint text, image/video, or audio rows. Derive
    # the used/media lengths from tensor shapes so padding itself does not
    # perform a GPU-to-host .item() synchronization on every denoising step.
    media_rows = int(img_pos.numel()) + int(audio_pos.numel())
    used = text_len + media_rows
    source_seq = int(x.shape[1])
    # H3's native branch is one live sequence and an optional alignment tail.
    # Keep independently packed documents and alternate frontends intact.
    packed = call_kwargs.get("packed_seq_params")
    refiner = call_kwargs.get("refiner_packed_seq_params")
    return not (
        x.shape[0] != 1
        or text_len <= 0
        or text_pos.numel() != text_len
        or source_seq < used
        or not _single_sequence(packed, used, source_seq)
        or not _single_sequence(refiner, text_len, text_len)
        or packed.keys()
        - {
            "cu_seqlens_q",
            "cu_seqlens_q_host",
            "max_seqlen_q",
            "txt_len",
            "video_spans",
        }
        or refiner.keys() - {"cu_seqlens_q", "cu_seqlens_q_host", "max_seqlen_q"}
    )


def _with_tail(cu: torch.Tensor) -> torch.Tensor:
    return cu if cu.numel() == 3 else torch.cat((cu, cu[-1:]))


def _uses_hybrid_window_attention(current_model: Any) -> bool:
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

    resolved = getattr(current_model, "_resolved_attention_backend", None)
    if (
        resolved is None
        and getattr(getattr(current_model, "arch", None), "hybrid_attention", None)
        is not None
    ):
        resolve = getattr(current_model, "_resolve_attention_backend_once", None)
        if callable(resolve):
            resolve()
            resolved = getattr(current_model, "_resolved_attention_backend", None)
    return resolved is AttentionBackendEnum.HYBRID_WINDOW_ATTN_H3


def _can_pad_packed_sequence(call_kwargs: dict, source_seq: int) -> bool:
    """Growing the main sequence is safe only when row-local tensors are unsharded."""
    tags = call_kwargs.get("block_token_tags")
    if torch.is_tensor(tags) and int(tags.shape[0]) != source_seq:
        return False
    combined = call_kwargs.get("block_combined_indices")
    if torch.is_tensor(combined) and int(combined.shape[0]) != source_seq:
        return False
    rope = call_kwargs.get("rope_cache")
    if isinstance(rope, tuple) and rope and torch.is_tensor(rope[0]):
        if int(rope[0].shape[0]) != source_seq:
            return False
    return True


def _pad_1d_tail(
    tensor: torch.Tensor, target: int, buf: torch.Tensor | None = None
) -> torch.Tensor:
    src_len = int(tensor.shape[0])
    if (
        buf is None
        or buf.shape != (target,)
        or buf.dtype != tensor.dtype
        or buf.device != tensor.device
    ):
        buf = torch.empty((target,), dtype=tensor.dtype, device=tensor.device)
    buf[:src_len].copy_(tensor)
    buf[src_len:].copy_(tensor[-1:].expand(target - src_len))
    return buf


def _pad_3d_seq_zero(
    tensor: torch.Tensor, target: int, buf: torch.Tensor | None = None
) -> torch.Tensor:
    src_len = int(tensor.shape[1])
    shape = (tensor.shape[0], target, tensor.shape[2])
    if (
        buf is None
        or buf.shape != shape
        or buf.dtype != tensor.dtype
        or buf.device != tensor.device
    ):
        buf = torch.zeros(shape, dtype=tensor.dtype, device=tensor.device)
    buf[:, :src_len, :].copy_(tensor)
    return buf


def _pad_rope_cache(
    rope_cache: tuple[torch.Tensor, torch.Tensor],
    padded_img_pos: torch.Tensor | None,
    current_model: Any,
    target_seq: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos_sin, positions = rope_cache
    build = getattr(current_model, "build_rope_cache", None)
    if callable(build) and padded_img_pos is not None:
        return build(padded_img_pos, device=cos_sin.device)
    padded_cos_sin = bcg_utils.pad_tensor_dim(cos_sin, dim=0, target=target_seq)
    padded_pos = torch.arange(
        target_seq, dtype=positions.dtype, device=positions.device
    )
    return (padded_cos_sin, padded_pos)


def pad_minimax_h3_prompt_kwargs(
    call_kwargs: dict, current_model: Any, buckets: tuple[int, ...]
) -> dict:
    branch = live_packed_prompt.get()
    if branch is None or _uses_hybrid_window_attention(current_model):
        # Unscoped callers and VDN-H3 hybrid attention must retain host bounds
        # in the BCG signature: single-GPU hybrid readout slices
        # out[video_start:video_end] inside the captured graph, which shifts
        # with text_len across prompts.
        return call_kwargs
    text_len = branch.text_len
    bucket = bcg_utils.select_text_bucket(text_len, buckets)
    if bucket is None:
        return call_kwargs

    used, source_seq = branch.base_bounds[1], branch.base_bounds[-1]
    media_rows = used - text_len
    target_seq = source_seq
    if branch.seq_bucket_align is not None and _can_pad_packed_sequence(
        call_kwargs, source_seq
    ):
        aligned = align_packed_seq_len(media_rows, bucket, branch.seq_bucket_align)
        if aligned > source_seq:
            target_seq = aligned

    # Keep live attention bounds in sync with the active bucket (warmup visits
    # multiple buckets in sequence before replaying the request's own bucket).
    branch.bounds = (
        (0, used, target_seq) if target_seq != source_seq else branch.base_bounds
    )

    if bucket not in branch.by_bucket:
        prompt = call_kwargs["prompt_embeds"]
        text_pos = _position_ids(call_kwargs["text_pos_info"])
        # Canonical [0, live, total] buffers allow aligned and padded prompts
        # to share a graph.
        if branch.offsets is None:
            packed_cu = call_kwargs["packed_seq_params"]["cu_seqlens_q"]
            refiner_cu = call_kwargs["refiner_packed_seq_params"]["cu_seqlens_q"]
            branch.offsets = (_with_tail(packed_cu), _with_tail(refiner_cu))
        packed_cu, refiner_cu = branch.offsets
        if target_seq > source_seq:
            packed_cu = torch.tensor(
                [0, used, target_seq], dtype=packed_cu.dtype, device=packed_cu.device
            )
        updates: dict[str, Any] = {
            "packed_seq_params": {
                "cu_seqlens_q": packed_cu,
                "max_seqlen_q": target_seq,
                "bcg_live_bounds": True,
                "bcg_capture_varlen": branch.capture_varlen,
            },
            "refiner_packed_seq_params": {
                "cu_seqlens_q": refiner_cu,
                "max_seqlen_q": bucket,
            },
        }
        if call_kwargs.get("refined_prompt_embeds_length") is not None:
            # Only the presence of refined embeddings affects the graph. The
            # eager embedding break reads the request's actual host length.
            updates["refined_prompt_embeds_length"] = bucket
        if text_len < bucket:
            updates["prompt_embeds"] = bcg_utils.pad_tensor_dim(
                prompt, dim=0, target=bucket
            )
            dummy = torch.arange(
                used,
                used + bucket - text_len,
                dtype=text_pos.dtype,
                device=text_pos.device,
            )
            updates["text_pos_info"] = _replace_position_ids(
                call_kwargs["text_pos_info"], torch.cat((text_pos.view(-1), dummy))
            )
        if target_seq > source_seq:
            img_pos_ids = call_kwargs.get("img_position_ids")
            padded_img_pos = None
            if torch.is_tensor(img_pos_ids):
                padded_img_pos = bcg_utils.pad_tensor_dim(
                    img_pos_ids, dim=1, target=target_seq
                )
                updates["img_position_ids"] = padded_img_pos
            tags = call_kwargs.get("block_token_tags")
            if torch.is_tensor(tags):
                updates["block_token_tags"] = bcg_utils.pad_tensor_dim(
                    tags, dim=0, target=target_seq
                )
            rope = call_kwargs.get("rope_cache")
            if isinstance(rope, tuple) and len(rope) == 2:
                updates["rope_cache"] = _pad_rope_cache(
                    rope, padded_img_pos, current_model, target_seq
                )
        branch.by_bucket[bucket] = updates

    out = {**call_kwargs, **branch.by_bucket[bucket]}
    if target_seq > source_seq:
        bufs = branch.seq_buffers.setdefault(bucket, {})
        for key in ("x", "audio_x"):
            t = call_kwargs.get(key)
            if torch.is_tensor(t) and t.dim() == 3 and int(t.shape[1]) == source_seq:
                buf = _pad_3d_seq_zero(t, target_seq, bufs.get(key))
                bufs[key] = buf
                out[key] = buf
        for key in ("inverse_indices", "block_combined_indices"):
            t = call_kwargs.get(key)
            if torch.is_tensor(t) and t.dim() == 1 and int(t.shape[0]) == source_seq:
                buf = _pad_1d_tail(t, target_seq, bufs.get(key))
                bufs[key] = buf
                out[key] = buf

    out.pop("local_embedding_layout", None)
    out.pop("local_logits_layout", None)
    # Contiguous AdaLN run boundaries depend on prompt length and are only used
    # outside captured graphs.
    out.pop("block_combined_runs", None)
    return out


bcg_utils.register_prompt_padder(
    is_minimax_h3_transformer, pad_minimax_h3_prompt_kwargs
)
