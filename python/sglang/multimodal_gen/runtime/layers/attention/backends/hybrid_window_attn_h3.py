# SPDX-License-Identifier: Apache-2.0
"""VDN-H3 window-softmax backend on the MiniMax-H3 packed layout.

An exact softmax over a chunk-aligned frame window: frame t belongs to chunk
t // chunk and attends to chunks [c - radius, c + radius]; frames 0 and F-1
are dense anchors; text and audio rows are dense both ways; padding rows sit
outside every mask; a per-(token, head) sigmoid gate scales the output. The
linear branch (``minimax_h3_vdn.py``) covers the window's complement. The
metadata is request-static and installed once per request through
``set_forward_context``. The window runs as a union of dense varlen
attention calls with their own query and key lengths: the dense-query rows
against all keys, then per-chunk gathered [globals | window | anchors] K/V;
same math as a masked kernel up to bf16 reduction order. CUDA runs those legs
on FlashAttention varlen, NPU on the Ascend fused-infer TND path.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from typing import Any

import msgspec
import torch

from sglang.multimodal_gen.configs.models.dits.minimax_h3_vdn import (
    VDNHybridAttentionArchConfig,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_vdn import VDNH3Layout
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)

_DIT_BLOCK_PREFIX = re.compile(r"^blocks\.(\d+)\.")


# The FlashAttention and Ascend kernels live behind their own platform's
# packages, so both are imported on first use rather than at module import.
@functools.lru_cache(maxsize=1)
def _flash_attn():
    from sglang.kernels.ops.attention.flash_attention import flash_attn_varlen_func
    from sglang.multimodal_gen.runtime.layers.attention.backends import flash_attn

    return flash_attn_varlen_func, flash_attn


@functools.lru_cache(maxsize=1)
def _ascend_fa():
    from sglang.multimodal_gen.runtime.layers.attention.backends import ascend_fa

    return ascend_fa


class HybridWindowAttentionH3Backend(AttentionBackend):
    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [64, 128]

    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        return AttentionBackendEnum.HYBRID_WINDOW_ATTN_H3

    @staticmethod
    def get_impl_cls() -> type[HybridWindowAttentionH3Impl]:
        return HybridWindowAttentionH3Impl

    @staticmethod
    def get_builder_cls() -> type[HybridWindowAttentionH3MetadataBuilder]:
        return HybridWindowAttentionH3MetadataBuilder


def window_mask_frames(
    hybrid: VDNHybridAttentionArchConfig, num_frames: int
) -> tuple[list[tuple[int, int]], set[int], set[int]]:
    """(clamped per-frame window bounds, dense-ROW frames, dense-COLUMN frames)."""
    bounds = [
        (max(lo, 0), min(hi, num_frames - 1))
        for lo, hi in hybrid.window_bounds(num_frames)
    ]
    anchors = {0, num_frames - 1} if hybrid.anchor_frames != "none" else set()
    dense_rows = anchors if hybrid.anchor_frames in ("rows", "both") else set()
    dense_cols = anchors if hybrid.anchor_frames in ("columns", "both") else set()
    return bounds, dense_rows, dense_cols


def _merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in sorted(ranges):
        if out and out[-1][1] >= a:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _cat_ranges(ranges: list[tuple[int, int]], *, device: torch.device) -> torch.Tensor:
    if not ranges:
        return torch.empty(0, dtype=torch.long, device=device)
    return torch.cat(
        [torch.arange(a, b, device=device, dtype=torch.long) for a, b in ranges]
    )


def _chunk_groups(
    raw_bounds: list[tuple[int, int]], dense_rows: set[int]
) -> list[list[int]]:
    # consecutive window frames with identical bounds share one varlen segment
    groups: list[list[int]] = []
    for f in range(len(raw_bounds)):
        if f in dense_rows:
            continue
        if (
            groups
            and raw_bounds[groups[-1][-1]] == raw_bounds[f]
            and groups[-1][-1] == f - 1
        ):
            groups[-1].append(f)
        else:
            groups.append([f])
    return groups


class _ChunkGroup(msgspec.Struct, frozen=True):
    frames: list[int]
    query_rows: torch.Tensor
    kv_rows: torch.Tensor


class _WindowPass(msgspec.Struct, frozen=True):
    query_rows: torch.Tensor
    query_slice: tuple[int, int] | None  # set when the query rows are contiguous
    kv_rows: torch.Tensor
    cu_q: torch.Tensor
    cu_k: torch.Tensor
    max_q: int
    max_k: int
    # the same cumulative lengths on the host: NPU takes python ints, and
    # reading them back off the device would sync once per pass
    cu_q_host: tuple[int, ...]
    cu_k_host: tuple[int, ...]


def _cumulative(lengths: list[int]) -> tuple[int, ...]:
    total = 0
    bounds = [0]
    for length in lengths:
        total += length
        bounds.append(total)
    return tuple(bounds)


def _window_pass(
    layout: VDNH3Layout, groups: list[_ChunkGroup], device: torch.device
) -> _WindowPass:
    query_lens = [int(group.query_rows.numel()) for group in groups]
    kv_lens = [int(group.kv_rows.numel()) for group in groups]
    frames = [frame for group in groups for frame in group.frames]
    contiguous = frames == list(range(frames[0], frames[0] + len(frames)))
    zero = torch.zeros(1, dtype=torch.long)
    return _WindowPass(
        query_rows=torch.cat([group.query_rows for group in groups]),
        query_slice=(
            (layout.frame_rows(frames[0])[0], layout.frame_rows(frames[-1])[1])
            if contiguous
            else None
        ),
        kv_rows=torch.cat([group.kv_rows for group in groups]),
        cu_q=torch.cat([zero, torch.tensor(query_lens).cumsum(0)]).to(
            device, torch.int32
        ),
        cu_k=torch.cat([zero, torch.tensor(kv_lens).cumsum(0)]).to(device, torch.int32),
        max_q=max(query_lens),
        max_k=max(kv_lens),
        cu_q_host=_cumulative(query_lens),
        cu_k_host=_cumulative(kv_lens),
    )


def _window_passes(
    layout: VDNH3Layout,
    groups: list[_ChunkGroup],
    max_gather_rows: int,
    device: torch.device,
) -> list[_WindowPass]:
    # one varlen call per pass; consecutive chunk groups fill up to max_gather_rows
    passes: list[_WindowPass] = []
    current: list[_ChunkGroup] = []
    current_rows = 0
    for group in groups:
        rows = int(group.kv_rows.numel())
        if current and current_rows + rows > max_gather_rows:
            passes.append(_window_pass(layout, current, device))
            current, current_rows = [], 0
        current.append(group)
        current_rows += rows
    if current:
        passes.append(_window_pass(layout, current, device))
    return passes


class _DecomposedPlan:
    """Query-row groups with identical kept key sets, as dense varlen calls:
    the dense-q rows against all ``used`` keys, then each chunk of frames
    against its gathered [globals | window | anchors] keys."""

    __slots__ = (
        "dense_q",
        "dense_cu_q",
        "dense_cu_k",
        "dense_cu_q_host",
        "dense_cu_k_host",
        "passes",
    )

    def __init__(
        self,
        layout: VDNH3Layout,
        hybrid: VDNHybridAttentionArchConfig,
        device: torch.device,
        max_gather_rows: int = 200_000,
    ) -> None:
        used, num_frames = layout.used, layout.num_frames
        bounds, dense_rows, dense_cols = window_mask_frames(hybrid, num_frames)
        rows = functools.partial(_cat_ranges, device=device)
        dense_ranges = _merge_ranges(
            layout.global_ranges + [layout.frame_rows(f) for f in sorted(dense_rows)]
        )
        self.dense_q = rows(dense_ranges)
        # built once: a tensor from a Python list costs a pageable H2D copy + sync
        self.dense_cu_q = torch.tensor(
            [0, int(self.dense_q.numel())], dtype=torch.int32, device=device
        )
        self.dense_cu_k = torch.tensor([0, used], dtype=torch.int32, device=device)
        self.dense_cu_q_host = (0, int(self.dense_q.numel()))
        self.dense_cu_k_host = (0, used)
        groups = []
        for frames in _chunk_groups(hybrid.window_bounds(num_frames), dense_rows):
            lo, hi = bounds[frames[0]]
            kv_frames = sorted(set(range(lo, hi + 1)) | dense_cols)
            groups.append(
                _ChunkGroup(
                    frames=frames,
                    query_rows=rows(
                        _merge_ranges([layout.frame_rows(f) for f in frames])
                    ),
                    kv_rows=rows(
                        _merge_ranges(
                            layout.global_ranges
                            + [layout.frame_rows(f) for f in kv_frames]
                        )
                    ),
                )
            )
        self.passes = _window_passes(layout, groups, max_gather_rows, device)
        window_rows = sum(int(p.query_rows.numel()) for p in self.passes)
        covered = int(self.dense_q.numel()) + window_rows
        if covered != used:
            raise ValueError(
                f"window decomposition covers {covered} of {used} packed rows"
            )


@dataclass
class HybridWindowAttentionH3Metadata(AttentionMetadata):
    layout: VDNH3Layout
    # radius >= F: the window IS dense attention and the linear branch is off
    full_cover: bool
    decomposed: _DecomposedPlan | None = None
    # (cos_sin [seq_len, rope_dim] bf16, positions [seq_len]) under Ulysses, else None
    rope_cache_full: tuple[torch.Tensor, torch.Tensor] | None = None


class HybridWindowAttentionH3MetadataBuilder(AttentionMetadataBuilder):
    def build(  # type: ignore[override]
        self,
        *,
        layout: VDNH3Layout,
        hybrid: VDNHybridAttentionArchConfig,
        device: torch.device,
        rope_cache_full: tuple[torch.Tensor, torch.Tensor] | None = None,
        current_timestep: int = 0,
        max_gather_rows: int = 200_000,
        **kwargs: dict[str, Any],
    ) -> HybridWindowAttentionH3Metadata:
        full_cover = hybrid.full_cover(layout.num_frames)
        decomposed = None
        if not full_cover:
            decomposed = _DecomposedPlan(
                layout, hybrid, device, max_gather_rows=max_gather_rows
            )
        return HybridWindowAttentionH3Metadata(
            current_timestep=current_timestep,
            layout=layout,
            full_cover=full_cover,
            decomposed=decomposed,
            rope_cache_full=rope_cache_full,
        )


def _attn_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    cu_q_host: tuple[int, ...],
    cu_k_host: tuple[int, ...],
    max_q: int,
    max_k: int,
    scale: float,
    use_ascend: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """One leg of the window: non-causal varlen attention whose query and key
    segment lengths differ, since each chunk's queries attend to a gathered
    [globals | window | anchors] key set."""
    if use_ascend:
        attn_out = _ascend_fa().fused_infer_attention_varlen(
            q,
            k,
            v,
            cu_q,
            cu_k,
            cu_seqlens_q_host=cu_q_host,
            cu_seqlens_k_host=cu_k_host,
            softmax_scale=scale,
        )
    else:
        flash_attn_varlen_func, flash_attn_backend = _flash_attn()
        attn_out = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
            softmax_scale=scale,
            causal=False,
            ver=flash_attn_backend.fa_ver,
            out=out,
        )
    attn_out = attn_out[0] if isinstance(attn_out, tuple) else attn_out
    if out is not None and attn_out.data_ptr() != out.data_ptr():
        out.copy_(attn_out)
        return out
    return attn_out


class HybridWindowAttentionH3Impl(AttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool,
        softmax_scale: float,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.softmax_scale = softmax_scale
        self.prefix = prefix
        match = _DIT_BLOCK_PREFIX.match(prefix)
        self.layer_idx = int(match.group(1)) if match else None
        # resolved here rather than per leg: is_npu() queries the device
        self._use_ascend = current_platform.is_npu()
        # non-DiT callers (the token refiner) resolve this backend too, and the
        # window's full-cover case is plain dense attention: both run on the
        # platform's own dense varlen impl, which shares this signature
        if self._use_ascend:
            dense_impl_cls = _ascend_fa().AscendFAImpl
        else:
            dense_impl_cls = _flash_attn()[1].FlashAttentionImpl
        self._dense_fallback = dense_impl_cls(
            num_heads=num_heads,
            head_size=head_size,
            causal=causal,
            softmax_scale=softmax_scale,
            num_kv_heads=num_kv_heads,
            prefix=prefix,
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        """Dense FlashAttention for the non-DiT layers this backend reaches."""
        return self._dense_fallback.forward(query, key, value, attn_metadata)

    def dense_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        return self._dense_fallback.forward_varlen(
            query,
            key,
            value,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            cu_seqlens_host=cu_seqlens_host,
        )

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
        attn_metadata: HybridWindowAttentionH3Metadata | None = None,
        softmax_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """query/key/value: [T, H, D] packed rows (post-norm, post-RoPE) ->
        [T, H, D]; ``softmax_gate`` [T, H] scales the output per (row, head).
        Rows at and past ``used`` (padding) are zero."""
        if self.layer_idx is not None and attn_metadata is None:
            raise RuntimeError(
                "hybrid_window_attn_h3 needs per-request attention metadata "
                "from the MiniMax-H3 denoising stage; none was set in the "
                "forward context."
            )
        if self.layer_idx is None:
            return self.dense_varlen(
                query,
                key,
                value,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                cu_seqlens_host=cu_seqlens_host or None,
            )

        meta = attn_metadata
        layout = meta.layout
        bounds = (
            cu_seqlens_host
            if cu_seqlens_host
            else tuple(int(item) for item in cu_seqlens.tolist())
        )
        used = int(bounds[1])
        if used != layout.used or query.shape[0] != layout.seq_len:
            raise ValueError(
                f"hybrid_window_attn_h3 metadata was built for used={layout.used} "
                f"of seq_len={layout.seq_len} rows, got used={used} of "
                f"{query.shape[0]}. The request metadata and the packed layout "
                "have diverged."
            )

        if meta.full_cover:
            out = self.dense_varlen(
                query,
                key,
                value,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                cu_seqlens_host=bounds,
            )
        else:
            out = self._decomposed(query, key, value, meta.decomposed, used)

        if softmax_gate is not None:
            out.mul_(softmax_gate.to(out.dtype).unsqueeze(-1))
        if used < out.shape[0]:
            out[used:].zero_()
        return out

    def _decomposed(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        plan: _DecomposedPlan,
        used: int,
    ) -> torch.Tensor:
        out = torch.empty_like(query)
        key_used = key[:used]
        value_used = value[:used]
        if not key_used.is_contiguous():
            key_used = key_used.contiguous()
        if not value_used.is_contiguous():
            value_used = value_used.contiguous()
        if plan.dense_q.numel():
            out[plan.dense_q] = _attn_varlen(
                torch.index_select(query, 0, plan.dense_q),
                key_used,
                value_used,
                cu_q=plan.dense_cu_q,
                cu_k=plan.dense_cu_k,
                cu_q_host=plan.dense_cu_q_host,
                cu_k_host=plan.dense_cu_k_host,
                max_q=int(plan.dense_q.numel()),
                max_k=used,
                scale=self.softmax_scale,
                use_ascend=self._use_ascend,
            )
        for window in plan.passes:
            # index_select on contiguous copies takes the vectorized gather kernel
            keys = torch.index_select(key_used, 0, window.kv_rows)
            values = torch.index_select(value_used, 0, window.kv_rows)
            if window.query_slice is not None:
                start, stop = window.query_slice
                _attn_varlen(
                    query[start:stop],
                    keys,
                    values,
                    cu_q=window.cu_q,
                    cu_k=window.cu_k,
                    cu_q_host=window.cu_q_host,
                    cu_k_host=window.cu_k_host,
                    max_q=window.max_q,
                    max_k=window.max_k,
                    scale=self.softmax_scale,
                    use_ascend=self._use_ascend,
                    out=out[start:stop],
                )
            else:
                out[window.query_rows] = _attn_varlen(
                    torch.index_select(query, 0, window.query_rows),
                    keys,
                    values,
                    cu_q=window.cu_q,
                    cu_k=window.cu_k,
                    cu_q_host=window.cu_q_host,
                    cu_k_host=window.cu_k_host,
                    max_q=window.max_q,
                    max_k=window.max_k,
                    scale=self.softmax_scale,
                    use_ascend=self._use_ascend,
                )
            del keys, values
        return out


__all__ = [
    "HybridWindowAttentionH3Backend",
    "HybridWindowAttentionH3Impl",
    "HybridWindowAttentionH3Metadata",
    "HybridWindowAttentionH3MetadataBuilder",
    "window_mask_frames",
]
