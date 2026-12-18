# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fused Triton kernels for Mistral 5 Nano & Flash ("NemoChonk").

All entrypoints are CUDA-graph safe (zero host syncs, static grid shapes per
token count) and use Programmatic Dependent Launch (PDL) on SM90+/Blackwell:
- 3-stream Wide Residual write, read+RMSNorm (single/dual), and fused
  write+read+RMSNorm.
- Soft-clamped squared ReLU (`clamped_relu2`).
- DSA indexer Q head-pad + UE8M0 FP8 quant + weight scaling, and fused K
  LayerNorm + UE8M0 FP8 quant + paged `index_k_packed` scatter store.
- Sigmoid-bias top-k MoE router supporting both `score` (Nano) and `logit`
  (Flash) bias spaces.
- Sparse-MQA causal attention (`sparse_mqa_prefill_triton`) over top-k selected
  KV slots (`head_dim=256`, BF16 split/packed KV, 528B packed FP8 KV, and
  split FP8 KV + block-128 pow2 scales) with automatic split-K for small
  batches, plus block-128 pow2 FP8 KV store (`fused_store_fp8_kv_block128`)
  and gather-dequant (`gather_dequant_fp8_kv_block128`).
- Fused GDP decode/verify prep (`fused_gdp_decode_prep`) combining width-4
  causal conv1d state update + SiLU + Q/K/V split + `z` extraction + `a`
  upper-bound decay clamp + `b` extraction directly from `in_proj` output.
"""

from __future__ import annotations

import functools
import math
from typing import Literal, NamedTuple, Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils.arch import is_arch_support_pdl

_FP8_E4M3_MAX: float = 448.0
_INT64_MIN = tl.constexpr(-(1 << 63))
_LOG2E: float = 1.4426950408889634
_SPARSE_MQA_HEAD_DIM: int = 256
_SPARSE_MQA_FP8_GROUP: int = 128
_SPARSE_MQA_FP8_ROW_BYTES: int = 528
_SPARSE_MQA_MAX_HEADS: int = 128
_SPARSE_MQA_BLOCK_N: int = 64
_SPARSE_MQA_MERGE_DV: int = 128
_SPARSE_MQA_MAX_SPLITS: int = 64
_SPARSE_MQA_MIN_TOPK_PER_SPLIT: int = 32
_SPARSE_MQA_MIN_TOPK_PER_EXTRA_SPLIT: int = 64

RouterBiasSpace = Literal["score", "logit"]


def _pdl_kwargs() -> tuple[bool, dict[str, bool]]:
    use_pdl = is_arch_support_pdl()
    return use_pdl, ({"launch_pdl": True} if use_pdl else {})


# ---------------------------------------------------------------------------
# 1. Fused 3-Stream Wide Residual (+ RMSNorm)
# ---------------------------------------------------------------------------


def compute_wide_residual_read_weight(read_logit: torch.Tensor) -> torch.Tensor:
    """Precompute FP32 read weights ``sigmoid(read_logit)`` of shape ``(S,)``."""
    return torch.sigmoid(read_logit.float()).contiguous()


def compute_wide_residual_write_factors(
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute FP32 ``(write_scale, retention)`` of shape ``(S,)``.

    ``write_scale = 2 * sigmoid(write_logit)``,
    ``retention = 1 - max_forget * sigmoid(-retention_logit)``.
    """
    write_scale = (2.0 * torch.sigmoid(write_logit.float())).contiguous()
    retention = (
        1.0 - float(max_forget) * torch.sigmoid(-retention_logit.float())
    ).contiguous()
    return write_scale, retention


@triton.jit
def _wide_residual_write_only_kernel(
    streams_ptr,
    out_streams_ptr,
    update_ptr,
    extra_update_ptr,
    write_scale_ptr,
    retention_ptr,
    streams_row_stride,
    out_streams_row_stride,
    update_row_stride,
    extra_update_row_stride,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    cols = tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = cols < HIDDEN_SIZE

    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    u = tl.load(update_ptr + row * update_row_stride + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    if HAS_EXTRA:
        u += tl.load(
            extra_update_ptr + row * extra_update_row_stride + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)

    in_row = streams_ptr + row * streams_row_stride
    out_row = out_streams_ptr + row * out_streams_row_stride
    for s in tl.static_range(NUM_STREAMS):
        x = tl.load(in_row + s * HIDDEN_SIZE + cols, mask=mask, other=0.0)
        ws = tl.load(write_scale_ptr + s).to(x.dtype).to(tl.float32)
        rt = tl.load(retention_ptr + s).to(x.dtype).to(tl.float32)
        y = tl.fma(u, ws, x.to(tl.float32) * rt).to(x.dtype)
        tl.store(out_row + s * HIDDEN_SIZE + cols, y, mask=mask)


@triton.jit
def _rmsnorm_store_row(
    mix,
    norm_weight_ptr,
    out_ptr,
    row,
    out_row_stride,
    cols,
    mask,
    eps,
    HIDDEN_SIZE: tl.constexpr,
) -> None:
    w = tl.load(norm_weight_ptr + cols, mask=mask, other=0.0)
    # Match eager path: wide-residual read casts to norm dtype before RMSNorm.
    x = tl.where(mask, mix.to(w.dtype).to(tl.float32), 0.0)
    var = tl.extra.cuda.libdevice.div_rn(
        tl.sum(x * x, axis=0), tl.full([], HIDDEN_SIZE, tl.float32)
    )
    out = (x * tl.extra.cuda.libdevice.rsqrt(var + eps) * w.to(tl.float32)).to(w.dtype)
    tl.store(out_ptr + row * out_row_stride + cols, out, mask=mask)


@triton.jit
def _wide_residual_write_read_rmsnorm_kernel(
    streams_ptr,
    out_streams_ptr,
    update_ptr,
    extra_update_ptr,
    write_scale_ptr,
    retention_ptr,
    read_weight1_ptr,
    norm_weight1_ptr,
    out1_ptr,
    read_weight2_ptr,
    norm_weight2_ptr,
    out2_ptr,
    streams_row_stride,
    out_streams_row_stride,
    update_row_stride,
    extra_update_row_stride,
    out1_row_stride,
    out2_row_stride,
    eps1,
    eps2,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    DO_WRITE: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    DO_READ2: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    if DO_WRITE:
        u = tl.load(
            update_ptr + row * update_row_stride + cols, mask=mask, other=0.0
        ).to(tl.float32)
        if HAS_EXTRA:
            u += tl.load(
                extra_update_ptr + row * extra_update_row_stride + cols,
                mask=mask,
                other=0.0,
            ).to(tl.float32)

    in_row = streams_ptr + row * streams_row_stride
    out_row = out_streams_ptr + row * out_streams_row_stride
    mix1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    mix2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    for s in tl.static_range(NUM_STREAMS):
        x = tl.load(in_row + s * HIDDEN_SIZE + cols, mask=mask, other=0.0)
        if DO_WRITE:
            ws = tl.load(write_scale_ptr + s).to(x.dtype).to(tl.float32)
            rt = tl.load(retention_ptr + s).to(x.dtype).to(tl.float32)
            x = tl.fma(u, ws, x.to(tl.float32) * rt).to(x.dtype)
            tl.store(out_row + s * HIDDEN_SIZE + cols, x, mask=mask)
        x_f = x.to(tl.float32)
        rw1 = tl.load(read_weight1_ptr + s).to(x.dtype).to(tl.float32)
        mix1 = tl.fma(rw1, x_f, mix1)
        if DO_READ2:
            rw2 = tl.load(read_weight2_ptr + s).to(x.dtype).to(tl.float32)
            mix2 = tl.fma(rw2, x_f, mix2)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    _rmsnorm_store_row(
        mix1,
        norm_weight1_ptr,
        out1_ptr,
        row,
        out1_row_stride,
        cols,
        mask,
        eps1,
        HIDDEN_SIZE,
    )
    if DO_READ2:
        _rmsnorm_store_row(
            mix2,
            norm_weight2_ptr,
            out2_ptr,
            row,
            out2_row_stride,
            cols,
            mask,
            eps2,
            HIDDEN_SIZE,
        )


@triton.jit
def _wide_residual_write_read_rmsnorm_tiled_kernel(
    streams_ptr,
    out_streams_ptr,
    update_ptr,
    extra_update_ptr,
    write_scale_ptr,
    retention_ptr,
    read_weight1_ptr,
    norm_weight1_ptr,
    out1_ptr,
    read_weight2_ptr,
    norm_weight2_ptr,
    out2_ptr,
    streams_row_stride,
    out_streams_row_stride,
    update_row_stride,
    extra_update_row_stride,
    out1_row_stride,
    out2_row_stride,
    eps1,
    eps2,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    TILE_D: tl.constexpr,
    NUM_TILES: tl.constexpr,
    DO_WRITE: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    DO_READ2: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    """Unmasked tiled 2-pass wide-residual write + dual read + RMSNorm.

    Eliminates power-of-2 padding waste (e.g. 5632 -> 8192) and register
    spilling by streaming ``TILE_D``-wide 128-bit-aligned tiles through
    registers while staging unnormalized mixes in L2-resident ``out1``/``out2``.
    """
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, TILE_D)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    in_row = streams_ptr + row * streams_row_stride
    out_row = out_streams_ptr + row * out_streams_row_stride
    upd_row = update_ptr + row * update_row_stride
    ext_row = extra_update_ptr + row * extra_update_row_stride
    out1_row = out1_ptr + row * out1_row_stride
    out2_row = out2_ptr + row * out2_row_stride

    out1_dtype = out1_ptr.dtype.element_ty
    out2_dtype = out2_ptr.dtype.element_ty

    sum_sq1_vec = tl.zeros((TILE_D,), dtype=tl.float32)
    sum_sq2_vec = tl.zeros((TILE_D,), dtype=tl.float32)

    for t in tl.static_range(NUM_TILES):
        cols = t * TILE_D + offs
        if DO_WRITE:
            u = tl.load(upd_row + cols).to(tl.float32)
            if HAS_EXTRA:
                u += tl.load(ext_row + cols).to(tl.float32)

        mix1 = tl.zeros((TILE_D,), dtype=tl.float32)
        mix2 = tl.zeros((TILE_D,), dtype=tl.float32)
        for s in tl.static_range(NUM_STREAMS):
            x = tl.load(in_row + s * HIDDEN_SIZE + cols, eviction_policy="evict_first")
            if DO_WRITE:
                ws = tl.load(write_scale_ptr + s).to(x.dtype).to(tl.float32)
                rt = tl.load(retention_ptr + s).to(x.dtype).to(tl.float32)
                x = tl.fma(u, ws, x.to(tl.float32) * rt).to(x.dtype)
                tl.store(
                    out_row + s * HIDDEN_SIZE + cols,
                    x,
                    eviction_policy="evict_first",
                )
            x_f = x.to(tl.float32)
            rw1 = tl.load(read_weight1_ptr + s).to(x.dtype).to(tl.float32)
            mix1 = tl.fma(rw1, x_f, mix1)
            if DO_READ2:
                rw2 = tl.load(read_weight2_ptr + s).to(x.dtype).to(tl.float32)
                mix2 = tl.fma(rw2, x_f, mix2)

        m1 = mix1.to(out1_dtype)
        tl.store(out1_row + cols, m1)
        m1_f = m1.to(tl.float32)
        sum_sq1_vec = tl.fma(m1_f, m1_f, sum_sq1_vec)
        if DO_READ2:
            m2 = mix2.to(out2_dtype)
            tl.store(out2_row + cols, m2)
            m2_f = m2.to(tl.float32)
            sum_sq2_vec = tl.fma(m2_f, m2_f, sum_sq2_vec)

    var1 = tl.extra.cuda.libdevice.div_rn(
        tl.sum(sum_sq1_vec, axis=0), tl.full([], HIDDEN_SIZE, tl.float32)
    )
    rstd1 = tl.extra.cuda.libdevice.rsqrt(var1 + eps1)
    if DO_READ2:
        var2 = tl.extra.cuda.libdevice.div_rn(
            tl.sum(sum_sq2_vec, axis=0), tl.full([], HIDDEN_SIZE, tl.float32)
        )
        rstd2 = tl.extra.cuda.libdevice.rsqrt(var2 + eps2)

    for t in tl.static_range(NUM_TILES):
        cols = t * TILE_D + offs
        m1 = tl.load(out1_row + cols).to(tl.float32)
        w1 = tl.load(norm_weight1_ptr + cols).to(tl.float32)
        tl.store(out1_row + cols, (m1 * rstd1 * w1).to(out1_dtype))
        if DO_READ2:
            m2 = tl.load(out2_row + cols).to(tl.float32)
            w2 = tl.load(norm_weight2_ptr + cols).to(tl.float32)
            tl.store(out2_row + cols, (m2 * rstd2 * w2).to(out2_dtype))


def _validate_wide_streams(
    streams: torch.Tensor, hidden_size: int, num_streams: int
) -> int:
    if streams.ndim != 2 or streams.stride(1) != 1:
        raise ValueError(
            f"Expected 2D last-dim contiguous streams, got shape={tuple(streams.shape)}, "
            f"stride={streams.stride()}."
        )
    expected_width = num_streams * hidden_size
    if streams.shape[1] != expected_width:
        raise ValueError(
            f"streams width ({streams.shape[1]}) != num_streams ({num_streams}) * "
            f"hidden_size ({hidden_size})."
        )
    return streams.shape[0]


def _wide_rmsnorm_num_warps(block_size: int) -> int:
    if block_size <= 1024:
        return 4
    if block_size <= 4096:
        return 8
    return 16


def wide_residual_write_only(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_scale: torch.Tensor,
    retention: torch.Tensor,
    *,
    extra_update: Optional[torch.Tensor] = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Fused 3-stream wide residual write: ``Y_k = retention_k * X_k + write_scale_k * U``.

    ``write_scale`` and ``retention`` are precomputed contiguous FP32 tensors of
    shape ``(num_streams,)``. Optional ``extra_update`` is summed into ``update``
    in registers (e.g., fusing routed + shared MoE outputs).
    """
    if update.ndim != 2 or update.stride(1) != 1:
        raise ValueError(
            f"Expected 2D last-dim contiguous update, got shape={tuple(update.shape)}, "
            f"stride={update.stride()}."
        )
    num_streams = write_scale.shape[0]
    if write_scale.shape != (num_streams,) or not write_scale.is_contiguous():
        raise ValueError(
            f"Expected contiguous 1D write_scale, got shape={tuple(write_scale.shape)}."
        )
    if retention.shape != (num_streams,) or not retention.is_contiguous():
        raise ValueError(
            f"Expected contiguous 1D retention of shape ({num_streams},), "
            f"got {tuple(retention.shape)}."
        )
    num_tokens, hidden_size = update.shape
    streams_tokens = _validate_wide_streams(streams, hidden_size, num_streams)
    if streams_tokens != num_tokens:
        raise ValueError(
            f"Token count mismatch: streams={streams_tokens}, update={num_tokens}."
        )
    if extra_update is not None:
        if extra_update.shape != update.shape or extra_update.stride(1) != 1:
            raise ValueError(
                f"Expected extra_update shape={tuple(update.shape)} with stride(1)==1, "
                f"got shape={tuple(extra_update.shape)}, stride={extra_update.stride()}."
            )

    out_streams = (
        streams
        if inplace
        else torch.empty_like(streams, memory_format=torch.contiguous_format)
    )
    if num_tokens == 0:
        return out_streams

    block_d = 1024
    use_pdl, launch_kwargs = _pdl_kwargs()
    grid = (num_tokens, triton.cdiv(hidden_size, block_d))
    _wide_residual_write_only_kernel[grid](
        streams,
        out_streams,
        update,
        update if extra_update is None else extra_update,
        write_scale,
        retention,
        streams.stride(0),
        out_streams.stride(0),
        update.stride(0),
        0 if extra_update is None else extra_update.stride(0),
        NUM_STREAMS=num_streams,
        HIDDEN_SIZE=hidden_size,
        BLOCK_D=block_d,
        HAS_EXTRA=extra_update is not None,
        USE_PDL=use_pdl,
        num_warps=4,
        **launch_kwargs,
    )
    return out_streams


def _launch_wide_read_rmsnorm(
    streams: torch.Tensor,
    update: Optional[torch.Tensor],
    extra_update: Optional[torch.Tensor],
    write_scale: Optional[torch.Tensor],
    retention: Optional[torch.Tensor],
    read_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    read_weight2: Optional[torch.Tensor],
    norm_weight2: Optional[torch.Tensor],
    eps2: float,
    inplace: bool,
) -> tuple[Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
    do_write = update is not None
    do_read2 = read_weight2 is not None or norm_weight2 is not None
    if do_read2 and (read_weight2 is None or norm_weight2 is None):
        raise ValueError("read_weight2 and norm_weight2 must be provided together.")

    hidden_size = norm_weight.shape[0]
    if norm_weight.ndim != 1 or not norm_weight.is_contiguous():
        raise ValueError(
            f"Expected contiguous 1D norm_weight, got shape={tuple(norm_weight.shape)}."
        )
    num_streams = read_weight.shape[0]
    if read_weight.shape != (num_streams,) or not read_weight.is_contiguous():
        raise ValueError(
            f"Expected contiguous 1D read_weight, got shape={tuple(read_weight.shape)}."
        )
    if do_read2:
        if norm_weight2.shape != (hidden_size,) or not norm_weight2.is_contiguous():
            raise ValueError(
                f"Expected contiguous norm_weight2 shape ({hidden_size},), "
                f"got {tuple(norm_weight2.shape)}."
            )
        if read_weight2.shape != (num_streams,) or not read_weight2.is_contiguous():
            raise ValueError(
                f"Expected contiguous read_weight2 shape ({num_streams},), "
                f"got {tuple(read_weight2.shape)}."
            )

    num_tokens = _validate_wide_streams(streams, hidden_size, num_streams)
    if do_write:
        if write_scale is None or retention is None:
            raise ValueError("write_scale and retention are required when writing.")
        if write_scale.shape != (num_streams,) or not write_scale.is_contiguous():
            raise ValueError(
                f"Expected contiguous write_scale shape ({num_streams},), "
                f"got {tuple(write_scale.shape)}."
            )
        if retention.shape != (num_streams,) or not retention.is_contiguous():
            raise ValueError(
                f"Expected contiguous retention shape ({num_streams},), "
                f"got {tuple(retention.shape)}."
            )
        if update.shape != (num_tokens, hidden_size) or update.stride(1) != 1:
            raise ValueError(
                f"Expected update shape ({num_tokens}, {hidden_size}) with stride(1)==1, "
                f"got shape={tuple(update.shape)}, stride={update.stride()}."
            )
        if extra_update is not None and (
            extra_update.shape != update.shape or extra_update.stride(1) != 1
        ):
            raise ValueError(
                f"Expected extra_update shape={tuple(update.shape)} with stride(1)==1, "
                f"got shape={tuple(extra_update.shape)}, stride={extra_update.stride()}."
            )

    out_streams = (
        (
            streams
            if inplace
            else torch.empty_like(streams, memory_format=torch.contiguous_format)
        )
        if do_write
        else None
    )
    out1 = torch.empty(
        (num_tokens, hidden_size), dtype=norm_weight.dtype, device=streams.device
    )
    out2 = (
        torch.empty(
            (num_tokens, hidden_size), dtype=norm_weight2.dtype, device=streams.device
        )
        if do_read2
        else None
    )
    if num_tokens == 0:
        return out_streams, out1, out2

    use_pdl, launch_kwargs = _pdl_kwargs()
    # Keep 1-pass BLOCK_SIZE kernel for small batches (decode CUDA graphs,
    # T <= 512: 2.0-2.6x lower latency) and use 2-pass unmasked TILE_D=512
    # kernel for large prefills (T > 512: 1.2-1.5x higher HBM bandwidth).
    if num_tokens > 512 and hidden_size >= 2048 and hidden_size % 512 == 0:
        tile_d = 512
        num_warps = 2 if num_tokens >= 2048 else 4
        _wide_residual_write_read_rmsnorm_tiled_kernel[(num_tokens,)](
            streams,
            streams if out_streams is None else out_streams,
            streams if update is None else update,
            streams if extra_update is None else extra_update,
            read_weight if write_scale is None else write_scale,
            read_weight if retention is None else retention,
            read_weight,
            norm_weight,
            out1,
            read_weight if read_weight2 is None else read_weight2,
            norm_weight if norm_weight2 is None else norm_weight2,
            out1 if out2 is None else out2,
            streams.stride(0),
            streams.stride(0) if out_streams is None else out_streams.stride(0),
            0 if update is None else update.stride(0),
            0 if extra_update is None else extra_update.stride(0),
            out1.stride(0),
            0 if out2 is None else out2.stride(0),
            float(eps),
            float(eps2),
            NUM_STREAMS=num_streams,
            HIDDEN_SIZE=hidden_size,
            TILE_D=tile_d,
            NUM_TILES=hidden_size // tile_d,
            DO_WRITE=do_write,
            HAS_EXTRA=do_write and extra_update is not None,
            DO_READ2=do_read2,
            USE_PDL=use_pdl,
            num_warps=num_warps,
            **launch_kwargs,
        )
        return out_streams, out1, out2

    block_size = triton.next_power_of_2(hidden_size)
    _wide_residual_write_read_rmsnorm_kernel[(num_tokens,)](
        streams,
        streams if out_streams is None else out_streams,
        streams if update is None else update,
        streams if extra_update is None else extra_update,
        read_weight if write_scale is None else write_scale,
        read_weight if retention is None else retention,
        read_weight,
        norm_weight,
        out1,
        read_weight if read_weight2 is None else read_weight2,
        norm_weight if norm_weight2 is None else norm_weight2,
        out1 if out2 is None else out2,
        streams.stride(0),
        streams.stride(0) if out_streams is None else out_streams.stride(0),
        0 if update is None else update.stride(0),
        0 if extra_update is None else extra_update.stride(0),
        out1.stride(0),
        0 if out2 is None else out2.stride(0),
        float(eps),
        float(eps2),
        NUM_STREAMS=num_streams,
        HIDDEN_SIZE=hidden_size,
        BLOCK_SIZE=block_size,
        DO_WRITE=do_write,
        HAS_EXTRA=do_write and extra_update is not None,
        DO_READ2=do_read2,
        USE_PDL=use_pdl,
        num_warps=_wide_rmsnorm_num_warps(block_size),
        **launch_kwargs,
    )
    return out_streams, out1, out2


@triton.jit
def _wide_residual_write_read_rmsnorm_mxfp8_kernel(
    streams_ptr,
    out_streams_ptr,
    update_ptr,
    extra_update_ptr,
    write_scale_ptr,
    retention_ptr,
    read_weight1_ptr,
    norm_weight1_ptr,
    q1_ptr,
    sf1_ptr,
    streams_row_stride,
    out_streams_row_stride,
    update_row_stride,
    extra_update_row_stride,
    q1_row_stride,
    eps1,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    NUM_K_TILES: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    """Fused 3-stream wide-residual write + read + RMSNorm + 128x4 swizzled MXFP8 quant."""
    row = tl.program_id(0).to(tl.int64)
    g_offs = tl.arange(0, BLOCK_GROUPS)
    g_mask = g_offs < NUM_GROUPS
    e_offs = tl.arange(0, 32)
    cols = g_offs[:, None] * 32 + e_offs[None, :]
    mask = g_mask[:, None]

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    u = tl.load(update_ptr + row * update_row_stride + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    if HAS_EXTRA:
        u += tl.load(
            extra_update_ptr + row * extra_update_row_stride + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)

    in_row = streams_ptr + row * streams_row_stride
    out_row = out_streams_ptr + row * out_streams_row_stride
    mix1 = tl.zeros((BLOCK_GROUPS, 32), dtype=tl.float32)
    for s in tl.static_range(NUM_STREAMS):
        x = tl.load(in_row + s * HIDDEN_SIZE + cols, mask=mask, other=0.0)
        ws = tl.load(write_scale_ptr + s).to(x.dtype).to(tl.float32)
        rt = tl.load(retention_ptr + s).to(x.dtype).to(tl.float32)
        x = tl.fma(u, ws, x.to(tl.float32) * rt).to(x.dtype)
        tl.store(out_row + s * HIDDEN_SIZE + cols, x, mask=mask)
        rw1 = tl.load(read_weight1_ptr + s).to(x.dtype).to(tl.float32)
        mix1 = tl.fma(rw1, x.to(tl.float32), mix1)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    w = tl.load(norm_weight1_ptr + cols, mask=mask, other=0.0)
    x_norm = tl.where(mask, mix1.to(w.dtype).to(tl.float32), 0.0)
    var = tl.extra.cuda.libdevice.div_rn(
        tl.sum(x_norm * x_norm), tl.full([], HIDDEN_SIZE, tl.float32)
    )
    rstd = tl.extra.cuda.libdevice.rsqrt(var + eps1)
    y_bf16 = (x_norm * rstd * w.to(tl.float32)).to(w.dtype).to(tl.float32)

    amax = tl.max(tl.abs(y_bf16), axis=1)
    raw_scale = amax * (1.0 / 448.0)
    bits = raw_scale.to(tl.int32, bitcast=True)
    exp_bits = (bits + 0x7FFFFF) >> 23
    exp_u8 = tl.where(amax > 0.0, tl.minimum(tl.maximum(exp_bits, 1), 254), 0).to(
        tl.uint8
    )
    scale_f32 = (exp_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    inv_scale = tl.where(amax > 0.0, 1.0 / scale_f32, 0.0)

    q = (y_bf16 * inv_scale[:, None]).to(tl.float8e4nv)
    tl.store(q1_ptr + row * q1_row_stride + cols, q, mask=mask)

    tile_m = row >> 7
    m_in = row & 127
    tile_k = g_offs >> 2
    k_in = g_offs & 3
    sf_idx = (
        ((tile_m * NUM_K_TILES + tile_k) << 9)
        + ((m_in & 31) << 4)
        + ((m_in >> 5) << 2)
        + k_in
    )
    tl.store(sf1_ptr + sf_idx, exp_u8, mask=g_mask)


def wide_residual_write_read_rmsnorm_mxfp8(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_scale: torch.Tensor,
    retention: torch.Tensor,
    read_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    extra_update: Optional[torch.Tensor] = None,
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused wide-residual write + read + RMSNorm emitting FlashInfer 128x4 MXFP8."""
    hidden_size = norm_weight.shape[0]
    if hidden_size % 32 != 0:
        raise ValueError(
            f"wide_residual_write_read_rmsnorm_mxfp8 requires hidden_size % 32 == 0, got {hidden_size}."
        )
    num_streams = read_weight.shape[0]
    num_tokens = _validate_wide_streams(streams, hidden_size, num_streams)
    out_streams = (
        streams
        if inplace
        else torch.empty_like(streams, memory_format=torch.contiguous_format)
    )
    num_groups = hidden_size // 32
    block_groups = triton.next_power_of_2(num_groups)
    num_k_tiles = (num_groups + 3) // 4
    num_m_tiles = (num_tokens + 127) // 128
    q1 = torch.empty(
        (num_tokens, hidden_size), dtype=torch.float8_e4m3fn, device=streams.device
    )
    sf1 = torch.empty(
        (num_m_tiles * num_k_tiles * 512,), dtype=torch.uint8, device=streams.device
    )
    if num_tokens == 0:
        return out_streams, q1, sf1

    use_pdl, launch_kwargs = _pdl_kwargs()
    block_size = triton.next_power_of_2(hidden_size)
    _wide_residual_write_read_rmsnorm_mxfp8_kernel[(num_tokens,)](
        streams,
        out_streams,
        update,
        update if extra_update is None else extra_update,
        write_scale,
        retention,
        read_weight,
        norm_weight,
        q1,
        sf1,
        streams.stride(0),
        out_streams.stride(0),
        update.stride(0),
        0 if extra_update is None else extra_update.stride(0),
        q1.stride(0),
        float(eps),
        NUM_STREAMS=num_streams,
        HIDDEN_SIZE=hidden_size,
        NUM_GROUPS=num_groups,
        BLOCK_GROUPS=block_groups,
        NUM_K_TILES=num_k_tiles,
        HAS_EXTRA=extra_update is not None,
        USE_PDL=use_pdl,
        num_warps=_wide_rmsnorm_num_warps(block_size),
        **launch_kwargs,
    )
    return out_streams, q1, sf1


def wide_residual_read_rmsnorm(
    streams: torch.Tensor,
    read_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    read_weight2: Optional[torch.Tensor] = None,
    norm_weight2: Optional[torch.Tensor] = None,
    eps2: float = 1e-6,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused 3-stream wide residual read + RMSNorm (single or dual read).

    Returns ``normed1`` when ``read_weight2 is None``, or ``(normed1, normed2)``
    when a second read+RMSNorm pair is supplied (e.g., shortcut MoE read +
    mixer read in a single pass over ``streams``). Also handles final
    ``residual_readout`` + ``norm``.
    """
    _, out1, out2 = _launch_wide_read_rmsnorm(
        streams=streams,
        update=None,
        extra_update=None,
        write_scale=None,
        retention=None,
        read_weight=read_weight,
        norm_weight=norm_weight,
        eps=eps,
        read_weight2=read_weight2,
        norm_weight2=norm_weight2,
        eps2=eps2,
        inplace=False,
    )
    if out2 is not None:
        return out1, out2
    return out1


def wide_residual_write_read_rmsnorm(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_scale: torch.Tensor,
    retention: torch.Tensor,
    read_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    extra_update: Optional[torch.Tensor] = None,
    read_weight2: Optional[torch.Tensor] = None,
    norm_weight2: Optional[torch.Tensor] = None,
    eps2: float = 1e-6,
    inplace: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Fused wide-residual write + 1 or 2 next-sublayer (read + RMSNorm) passes.

    Returns ``(new_streams, normed1)`` for a single read, or
    ``(new_streams, normed1, normed2)`` when ``read_weight2`` / ``norm_weight2``
    are provided.
    """
    out_streams, out1, out2 = _launch_wide_read_rmsnorm(
        streams=streams,
        update=update,
        extra_update=extra_update,
        write_scale=write_scale,
        retention=retention,
        read_weight=read_weight,
        norm_weight=norm_weight,
        eps=eps,
        read_weight2=read_weight2,
        norm_weight2=norm_weight2,
        eps2=eps2,
        inplace=inplace,
    )
    assert out_streams is not None
    if out2 is not None:
        return out_streams, out1, out2
    return out_streams, out1


# ---------------------------------------------------------------------------
# 2. Fused Clamped Squared ReLU
# ---------------------------------------------------------------------------


@triton.jit
def _clamped_relu2_kernel(
    x_ptr,
    out_ptr,
    num_elements,
    clamp_limit,
    inv_clamp_limit,
    BLOCK_SIZE: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    clamped = clamp_limit * tl.extra.cuda.libdevice.tanh(x * inv_clamp_limit)
    relu = tl.maximum(0.0, clamped, tl.PropagateNan.ALL)
    tl.store(out_ptr + offsets, (relu * relu).to(out_ptr.dtype.element_ty), mask=mask)


def clamped_relu2(
    x: torch.Tensor,
    clamp_limit: float = 16.0,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused soft-clamped squared ReLU: ``relu(c * tanh(x.float() / c))^2``;
    ``out`` must be contiguous and shaped like ``x``."""
    if not math.isfinite(clamp_limit) or clamp_limit <= 0.0:
        raise ValueError(f"clamp_limit must be finite and > 0, got {clamp_limit!r}.")
    if not x.is_contiguous():
        x = x.contiguous()
    if out is None:
        out = torch.empty_like(x)
    elif out.shape != x.shape or not out.is_contiguous():
        raise ValueError(
            f"out must be contiguous with shape {tuple(x.shape)}, got "
            f"{tuple(out.shape)}."
        )
    num_elements = x.numel()
    if num_elements == 0:
        return out
    block_size = 1024
    use_pdl, launch_kwargs = _pdl_kwargs()
    _clamped_relu2_kernel[(triton.cdiv(num_elements, block_size),)](
        x,
        out,
        num_elements,
        float(clamp_limit),
        1.0 / float(clamp_limit),
        BLOCK_SIZE=block_size,
        USE_PDL=use_pdl,
        num_warps=4,
        **launch_kwargs,
    )
    return out


@triton.jit
def _clamped_relu2_mxfp8_kernel(
    x_ptr,
    q_ptr,
    sf_ptr,
    x_row_stride,
    q_row_stride,
    D: tl.constexpr,
    NUM_K_TILES: tl.constexpr,
    CLAMP_LIMIT: tl.constexpr,
    INV_CLAMP: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    """Fused soft-clamped ReLU^2 + FlashInfer 128x4 swizzled MXFP8 quantization."""
    row = tl.program_id(0).to(tl.int64)
    g_blk = tl.program_id(1).to(tl.int64)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    g_offs = g_blk * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
    g_mask = g_offs < (D // 32)
    e_offs = tl.arange(0, 32)
    cols = g_offs[:, None] * 32 + e_offs[None, :]
    mask = g_mask[:, None]

    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    clamped = CLAMP_LIMIT * tl.extra.cuda.libdevice.tanh(x * INV_CLAMP)
    relu = tl.maximum(0.0, clamped, tl.PropagateNan.ALL)
    # Match eager BF16 activation rounding before MXFP8 quantization.
    y_bf16 = (relu * relu).to(tl.bfloat16).to(tl.float32)

    amax = tl.max(tl.abs(y_bf16), axis=1)
    raw_scale = amax * (1.0 / 448.0)
    bits = raw_scale.to(tl.int32, bitcast=True)
    exp_bits = (bits + 0x7FFFFF) >> 23
    exp_u8 = tl.where(amax > 0.0, tl.minimum(tl.maximum(exp_bits, 1), 254), 0).to(
        tl.uint8
    )
    scale_f32 = (exp_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    inv_scale = tl.where(amax > 0.0, 1.0 / scale_f32, 0.0)

    q = (y_bf16 * inv_scale[:, None]).to(tl.float8e4nv)
    tl.store(q_ptr + row * q_row_stride + cols, q, mask=mask)

    tile_m = row >> 7
    m_in = row & 127
    tile_k = g_offs >> 2
    k_in = g_offs & 3
    sf_idx = (
        ((tile_m * NUM_K_TILES + tile_k) << 9)
        + ((m_in & 31) << 4)
        + ((m_in >> 5) << 2)
        + k_in
    )
    tl.store(sf_ptr + sf_idx, exp_u8, mask=g_mask)


def clamped_relu2_mxfp8(
    x: torch.Tensor,
    clamp_limit: float = 16.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused soft-clamped ReLU^2 emitting FlashInfer 128x4 swizzled MXFP8."""
    if not math.isfinite(clamp_limit) or clamp_limit <= 0.0:
        raise ValueError(f"clamp_limit must be finite and > 0, got {clamp_limit!r}.")
    if x.ndim != 2 or x.stride(1) != 1 or x.shape[1] % 32 != 0:
        raise ValueError(
            f"clamped_relu2_mxfp8 requires 2D last-dim contiguous input with D % 32 == 0, "
            f"got shape={tuple(x.shape)}, stride={x.stride()}."
        )
    num_tokens, dim = x.shape
    num_groups = dim // 32
    num_k_tiles = (num_groups + 3) // 4
    num_m_tiles = (num_tokens + 127) // 128
    q = torch.empty((num_tokens, dim), dtype=torch.float8_e4m3fn, device=x.device)
    sf = torch.empty(
        (num_m_tiles * num_k_tiles * 512,), dtype=torch.uint8, device=x.device
    )
    if num_tokens == 0:
        return q, sf

    bg = min(16, triton.next_power_of_2(num_groups))
    use_pdl, launch_kwargs = _pdl_kwargs()
    _clamped_relu2_mxfp8_kernel[(num_tokens, triton.cdiv(num_groups, bg))](
        x,
        q,
        sf,
        x.stride(0),
        q.stride(0),
        D=dim,
        NUM_K_TILES=num_k_tiles,
        CLAMP_LIMIT=float(clamp_limit),
        INV_CLAMP=1.0 / float(clamp_limit),
        BLOCK_GROUPS=bg,
        USE_PDL=use_pdl,
        num_warps=4,
        **launch_kwargs,
    )
    return q, sf


# ---------------------------------------------------------------------------
# 3. Fused DSA Indexer Quantization & Paged K-Cache Store Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _ue8m0_pow2_scale(amax, amax_floor, FP8_MAX: tl.constexpr):
    """Exact upward power-of-two FP32 scale and zero-safe reciprocal."""
    amax = tl.maximum(amax, amax_floor)
    raw_scale = amax / FP8_MAX
    scale_bits = (raw_scale.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    scale = scale_bits.to(tl.float32, bitcast=True)
    inv_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
    return scale, inv_scale


@triton.jit
def _fused_indexer_q_quant_kernel(
    q_ptr,
    q_s0,
    q_s1,
    weights_ptr,
    weights_s0,
    q_fp8_ptr,
    q_fp8_s0,
    q_fp8_s1,
    weights_out_ptr,
    weights_out_s0,
    weights_scale,
    amax_floor,
    N_HEADS: tl.constexpr,
    N_HEADS_PADDED: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    BLOCK_PAD_H: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    h_offs = tl.arange(0, BLOCK_H)
    d_offs = tl.arange(0, BLOCK_DIM)
    h_mask = h_offs < N_HEADS
    d_mask = d_offs < HEAD_DIM
    mask_2d = h_mask[:, None] & d_mask[None, :]

    q_ptrs = q_ptr + token * q_s0 + h_offs[:, None] * q_s1 + d_offs[None, :]
    vals = tl.load(q_ptrs, mask=mask_2d, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(vals), axis=1)
    q_scale, inv_scale = _ue8m0_pow2_scale(amax, amax_floor, FP8_MAX)
    quant = tl.clamp(vals * inv_scale[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)

    out_q_base = q_fp8_ptr + token * q_fp8_s0
    tl.store(
        out_q_base + h_offs[:, None] * q_fp8_s1 + d_offs[None, :],
        quant,
        mask=mask_2d,
    )

    w = tl.load(weights_ptr + token * weights_s0 + h_offs, mask=h_mask, other=0.0).to(
        tl.float32
    )
    out_w_base = weights_out_ptr + token * weights_out_s0
    tl.store(out_w_base + h_offs, (w * weights_scale) * q_scale, mask=h_mask)

    if N_HEADS_PADDED > N_HEADS:
        pad_h = N_HEADS + tl.arange(0, BLOCK_PAD_H)
        pad_h_mask = pad_h < N_HEADS_PADDED
        zeros_q = tl.zeros((BLOCK_PAD_H, BLOCK_DIM), dtype=tl.float8e4nv)
        tl.store(
            out_q_base + pad_h[:, None] * q_fp8_s1 + d_offs[None, :],
            zeros_q,
            mask=pad_h_mask[:, None] & d_mask[None, :],
        )
        zeros_w = tl.zeros((BLOCK_PAD_H,), dtype=tl.float32)
        tl.store(out_w_base + pad_h, zeros_w, mask=pad_h_mask)


def fused_indexer_q_quant(
    q: torch.Tensor,
    weights: torch.Tensor,
    *,
    n_heads_padded: int = 32,
    weights_scale: Optional[float] = None,
    amax_floor: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused DSA indexer Q head-pad + block-128 UE8M0 FP8 quant + weight scaling.

    Pads ``n_heads`` (e.g., 4 or 8) up to ``n_heads_padded`` (32 for DeepGEMM
    ``fp8_paged_mqa_logits``) and folds ``q_scale * weights_scale`` into the
    returned FP32 head weights in one kernel pass.
    """
    if q.ndim != 3 or q.stride(-1) != 1:
        raise ValueError(
            f"Expected 3D last-dim contiguous q (T, H, D), got shape={tuple(q.shape)}, "
            f"stride={q.stride()}."
        )
    num_tokens, n_heads, head_dim = q.shape
    if head_dim != 128:
        raise ValueError(f"Expected indexer head_dim=128, got {head_dim}.")
    if weights.shape != (num_tokens, n_heads) or weights.stride(-1) != 1:
        raise ValueError(
            f"Expected weights shape ({num_tokens}, {n_heads}) with stride(-1)==1, "
            f"got shape={tuple(weights.shape)}, stride={weights.stride()}."
        )
    if n_heads_padded < n_heads:
        raise ValueError(
            f"n_heads_padded ({n_heads_padded}) must be >= n_heads ({n_heads})."
        )
    if not math.isfinite(amax_floor) or amax_floor < 0.0:
        raise ValueError(
            f"amax_floor must be finite and non-negative, got {amax_floor!r}."
        )

    if weights_scale is None:
        weights_scale = (head_dim**-0.5) * (n_heads**-0.5)

    q_fp8 = torch.empty(
        (num_tokens, n_heads_padded, head_dim),
        dtype=torch.float8_e4m3fn,
        device=q.device,
    )
    weights_out = torch.empty(
        (num_tokens, n_heads_padded), dtype=torch.float32, device=q.device
    )
    if num_tokens == 0:
        return q_fp8, weights_out

    pad_heads = max(1, n_heads_padded - n_heads)
    use_pdl, launch_kwargs = _pdl_kwargs()
    _fused_indexer_q_quant_kernel[(num_tokens,)](
        q,
        q.stride(0),
        q.stride(1),
        weights,
        weights.stride(0),
        q_fp8,
        q_fp8.stride(0),
        q_fp8.stride(1),
        weights_out,
        weights_out.stride(0),
        float(weights_scale),
        float(amax_floor),
        N_HEADS=n_heads,
        N_HEADS_PADDED=n_heads_padded,
        HEAD_DIM=head_dim,
        BLOCK_H=triton.next_power_of_2(n_heads),
        BLOCK_DIM=triton.next_power_of_2(head_dim),
        BLOCK_PAD_H=triton.next_power_of_2(pad_heads),
        FP8_MAX=_FP8_E4M3_MAX,
        USE_PDL=use_pdl,
        num_warps=4,
        **launch_kwargs,
    )
    return q_fp8, weights_out


@triton.jit
def _fused_indexer_k_norm_quant_store_kernel(
    k_ptr,
    k_stride,
    norm_w_ptr,
    norm_b_ptr,
    loc_ptr,
    cache_fp8_ptr,
    cache_scale_ptr,
    page_stride_bytes,
    eps,
    amax_floor,
    HEAD_DIM: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    tok = tl.program_id(0).to(tl.int64)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    slot = tl.load(loc_ptr + tok).to(tl.int64)
    if slot < 0:
        return

    offsets = tl.arange(0, BLOCK_DIM)
    mask = offsets < HEAD_DIM
    vals = tl.load(k_ptr + tok * k_stride + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    w = tl.load(norm_w_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(vals, axis=0) / HEAD_DIM
    diff = tl.where(mask, vals - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / HEAD_DIM
    rstd = tl.extra.cuda.libdevice.rsqrt(var + eps)
    normed = (vals - mean) * rstd * w
    if HAS_BIAS:
        b = tl.load(norm_b_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        normed = normed + b
    # Match eager LayerNorm output rounding before FP8 quantization.
    normed = tl.where(mask, normed.to(k_ptr.dtype.element_ty).to(tl.float32), 0.0)

    k_scale, inv_scale = _ue8m0_pow2_scale(
        tl.max(tl.abs(normed), axis=0), amax_floor, FP8_MAX
    )
    k_fp8 = tl.clamp(normed * inv_scale, -FP8_MAX, FP8_MAX).to(tl.float8e4nv)

    page = slot // PAGE_SIZE
    offset = slot % PAGE_SIZE
    page_base_bytes = page * page_stride_bytes
    tl.store(
        cache_fp8_ptr + page_base_bytes + offset * HEAD_DIM + offsets,
        k_fp8,
        mask=mask,
    )
    scale_idx = (page_base_bytes + PAGE_SIZE * HEAD_DIM) // 4 + offset
    tl.store(cache_scale_ptr + scale_idx, k_scale)


def fused_indexer_k_norm_quant_store(
    k: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: Optional[torch.Tensor],
    loc: torch.Tensor,
    index_k_packed: torch.Tensor,
    *,
    eps: float = 1e-6,
    page_size: int = 64,
    amax_floor: float = 1e-10,
) -> None:
    """Fused DSA indexer K LayerNorm + UE8M0 FP8 quant + paged cache scatter write.

    Writes directly into ``index_k_packed`` (per-layer uint8 buffer of shape
    ``(num_pages, page_size * (head_dim + 4))`` or
    ``(num_pages, page_size, head_dim + 4)``) matching
    ``Mistral5DsaAttnBackend.index_k_packed[layer_idx]``.
    """
    if k.ndim != 2 or k.stride(-1) != 1:
        raise ValueError(
            f"Expected 2D last-dim contiguous k (T, D), got shape={tuple(k.shape)}, "
            f"stride={k.stride()}."
        )
    num_tokens, head_dim = k.shape
    if head_dim != 128:
        raise ValueError(f"Expected indexer head_dim=128, got {head_dim}.")
    if norm_weight.shape != (head_dim,) or not norm_weight.is_contiguous():
        raise ValueError(
            f"Expected contiguous norm_weight shape ({head_dim},), "
            f"got {tuple(norm_weight.shape)}."
        )
    if norm_bias is not None and (
        norm_bias.shape != (head_dim,) or not norm_bias.is_contiguous()
    ):
        raise ValueError(
            f"Expected contiguous norm_bias shape ({head_dim},), "
            f"got {tuple(norm_bias.shape)}."
        )
    if index_k_packed.dtype != torch.uint8:
        raise ValueError(
            f"Expected uint8 index_k_packed buffer, got {index_k_packed.dtype}."
        )
    expected_page_bytes = page_size * (head_dim + 4)
    if index_k_packed.ndim == 2:
        if (
            index_k_packed.shape[1] != expected_page_bytes
            or index_k_packed.stride(1) != 1
        ):
            raise ValueError(
                f"Expected index_k_packed shape (num_pages, {expected_page_bytes}) "
                f"with stride(1)==1, got shape={tuple(index_k_packed.shape)}, "
                f"stride={index_k_packed.stride()}."
            )
    elif index_k_packed.ndim == 3:
        if (
            index_k_packed.shape[1] != page_size
            or index_k_packed.shape[2] != head_dim + 4
            or not index_k_packed.is_contiguous()
        ):
            raise ValueError(
                f"Expected contiguous 3D index_k_packed "
                f"(num_pages, {page_size}, {head_dim + 4}), "
                f"got shape={tuple(index_k_packed.shape)}."
            )
    else:
        raise ValueError(
            f"Expected 2D or 3D index_k_packed, got ndim={index_k_packed.ndim}."
        )
    page_stride_bytes = index_k_packed.stride(0)
    if page_stride_bytes % 4 != 0:
        raise ValueError(
            f"index_k_packed page stride ({page_stride_bytes}) must be divisible by 4."
        )
    loc_flat = loc.reshape(-1)
    if not loc_flat.is_contiguous():
        loc_flat = loc_flat.contiguous()
    if loc_flat.shape[0] != num_tokens:
        raise ValueError(
            f"loc length ({loc_flat.shape[0]}) != num_tokens ({num_tokens})."
        )
    if not math.isfinite(amax_floor) or amax_floor < 0.0:
        raise ValueError(
            f"amax_floor must be finite and non-negative, got {amax_floor!r}."
        )

    if num_tokens == 0:
        return

    cache_fp8 = index_k_packed.view(torch.float8_e4m3fn)
    cache_scale = index_k_packed.view(torch.float32)
    use_pdl, launch_kwargs = _pdl_kwargs()
    _fused_indexer_k_norm_quant_store_kernel[(num_tokens,)](
        k,
        k.stride(0),
        norm_weight,
        norm_weight if norm_bias is None else norm_bias,
        loc_flat,
        cache_fp8,
        cache_scale,
        page_stride_bytes,
        float(eps),
        float(amax_floor),
        HEAD_DIM=head_dim,
        BLOCK_DIM=triton.next_power_of_2(head_dim),
        PAGE_SIZE=page_size,
        HAS_BIAS=norm_bias is not None,
        FP8_MAX=_FP8_E4M3_MAX,
        USE_PDL=use_pdl,
        num_warps=1,
        **launch_kwargs,
    )


@triton.jit
def _gather_paged_index_k_kernel(
    cache_fp8_ptr,
    cache_scale_ptr,
    slots_ptr,
    out_k_ptr,
    out_scale_ptr,
    num_tokens,
    page_stride_bytes,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    pid = tl.program_id(0).to(tl.int64)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    d = tl.arange(0, HEAD_DIM)
    base_t = pid * BLOCK_T
    for dt in tl.static_range(BLOCK_T):
        t = base_t + dt
        if t < num_tokens:
            slot = tl.load(slots_ptr + t).to(tl.int64)
            page = slot // PAGE_SIZE
            offset = slot % PAGE_SIZE
            page_base_bytes = page * page_stride_bytes
            k_fp8 = tl.load(cache_fp8_ptr + page_base_bytes + offset * HEAD_DIM + d)
            scale_idx = (page_base_bytes + PAGE_SIZE * HEAD_DIM) // 4 + offset
            k_scale = tl.load(cache_scale_ptr + scale_idx)
            tl.store(out_k_ptr + t * HEAD_DIM + d, k_fp8)
            tl.store(out_scale_ptr + t, k_scale)


def gather_paged_index_k(
    index_k_packed: torch.Tensor,
    slots: torch.Tensor,
    *,
    head_dim: int = 128,
    page_size: int = 64,
    pad_align: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather paged FP8 index keys and FP32 scales into contiguous tensors for
    ``deep_gemm.fp8_mqa_logits`` (padded to a multiple of ``pad_align``)."""
    if index_k_packed.dtype != torch.uint8:
        raise ValueError(
            f"Expected uint8 index_k_packed buffer, got {index_k_packed.dtype}."
        )
    if head_dim != 128:
        raise ValueError(f"Expected indexer head_dim=128, got {head_dim}.")
    page_stride_bytes = index_k_packed.stride(0)
    if page_stride_bytes % 4 != 0:
        raise ValueError(
            f"index_k_packed page stride ({page_stride_bytes}) must be divisible by 4."
        )
    slots_flat = slots.reshape(-1)
    if not slots_flat.is_contiguous():
        slots_flat = slots_flat.contiguous()
    num_tokens = slots_flat.shape[0]
    padded_tokens = (
        ((num_tokens + pad_align - 1) // pad_align) * pad_align if num_tokens > 0 else 0
    )
    out_k = torch.empty(
        (padded_tokens, head_dim),
        dtype=torch.float8_e4m3fn,
        device=index_k_packed.device,
    )
    out_scale = torch.empty(
        (padded_tokens,), dtype=torch.float32, device=index_k_packed.device
    )
    if num_tokens == 0:
        return out_k, out_scale
    if padded_tokens > num_tokens:
        out_k[num_tokens:].zero_()
        out_scale[num_tokens:].zero_()

    cache_fp8 = index_k_packed.view(torch.float8_e4m3fn)
    cache_scale = index_k_packed.view(torch.float32)
    block_t = 4
    use_pdl, launch_kwargs = _pdl_kwargs()
    _gather_paged_index_k_kernel[(triton.cdiv(num_tokens, block_t),)](
        cache_fp8,
        cache_scale,
        slots_flat,
        out_k,
        out_scale,
        num_tokens,
        page_stride_bytes,
        HEAD_DIM=head_dim,
        PAGE_SIZE=page_size,
        BLOCK_T=block_t,
        USE_PDL=use_pdl,
        num_warps=4,
        **launch_kwargs,
    )
    return out_k, out_scale


# ---------------------------------------------------------------------------
# 4. Fused Sigmoid-Bias Top-K Router
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["logits_stride", "routed_scale"])
def _fused_sigmoid_bias_topk_kernel(
    logits_ptr,
    bias_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    is_padding_ptr,
    logits_stride,
    routed_scale,
    NUM_EXPERTS: tl.constexpr,
    TOPK: tl.constexpr,
    BIAS_ON_LOGITS: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BITONIC: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    row_ptr = logits_ptr + row * logits_stride
    cols = tl.arange(0, BLOCK_E)
    col_mask = cols < NUM_EXPERTS
    logits = tl.load(row_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    keys = logits + bias if BIAS_ON_LOGITS else tl.sigmoid(logits) + bias
    keys = tl.where(keys != keys, float("inf"), keys)

    # Order-preserving IEEE-754 float32 -> int32 mapping, tie-breaking to lower expert id.
    bits = keys.to(tl.int32, bitcast=True)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    packed = (ordered.to(tl.int64) << 32) | (BLOCK_E - 1 - cols).to(tl.int64)
    packed = tl.where(col_mask, packed, _INT64_MIN)

    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < TOPK
    if BITONIC:
        top = tl.topk(packed, BLOCK_K)
        topk_ids = (BLOCK_E - 1 - (top & 0x7FFFFFFF)).to(tl.int32)
    else:
        topk_ids = tl.zeros((BLOCK_K,), dtype=tl.int32)
        for k in tl.static_range(TOPK):
            best = tl.max(packed, axis=0)
            packed = tl.where(packed == best, _INT64_MIN, packed)
            best_id = (BLOCK_E - 1 - (best & 0x7FFFFFFF)).to(tl.int32)
            topk_ids = tl.where(k_cols == k, best_id, topk_ids)

    weights = tl.load(row_ptr + topk_ids, mask=k_mask, other=0.0).to(tl.float32)
    weights = tl.where(k_mask, tl.sigmoid(weights), 0.0)
    if RENORMALIZE:
        weights = weights / (tl.sum(weights, axis=0) + 1e-20)
    weights = weights * routed_scale

    if HAS_PADDING:
        is_pad = tl.load(is_padding_ptr + row)
        topk_ids = tl.where(is_pad, -1, topk_ids)
        weights = tl.where(is_pad, 0.0, weights)

    tl.store(topk_ids_ptr + row * TOPK + k_cols, topk_ids, mask=k_mask)
    tl.store(topk_weights_ptr + row * TOPK + k_cols, weights, mask=k_mask)


def fused_sigmoid_bias_topk(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int = 10,
    *,
    routed_scale: float = 1.0,
    bias_space: RouterBiasSpace = "score",
    renormalize: bool = True,
    is_padding: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused sigmoid-bias top-k MoE router for both ``score`` (Nano) and ``logit`` (Flash).

    Selects top-k experts by ``sigmoid(logits) + bias`` (``bias_space="score"``)
    or ``logits + bias`` (``bias_space="logit"``), then returns unbiased
    ``sigmoid(logits)`` weights (renormalized when ``renormalize=True``) scaled
    by ``routed_scale`` along with ``int32`` ``topk_ids``.

    Note: when plugged into SGLang's ``TopK(custom_routing_function=...)``,
    pass ``routed_scale=1.0`` because ``TopK`` folds ``routed_scaling_factor``
    afterward; when bypassing ``TopK``, pass ``routed_scale=3.16`` directly.
    """
    if logits.ndim != 2 or logits.stride(1) != 1:
        raise ValueError(
            f"Expected 2D last-dim contiguous logits (T, E), got shape={tuple(logits.shape)}, "
            f"stride={logits.stride()}."
        )
    num_tokens, num_experts = logits.shape
    if bias.shape != (num_experts,) or not bias.is_contiguous():
        raise ValueError(
            f"Expected contiguous 1D bias shape ({num_experts},), got {tuple(bias.shape)}."
        )
    if not (0 < topk <= num_experts):
        raise ValueError(f"Expected 0 < topk <= {num_experts}, got topk={topk}.")
    if bias_space == "score":
        bias_on_logits = False
    elif bias_space == "logit":
        bias_on_logits = True
    else:
        raise ValueError(
            f"Unsupported bias_space={bias_space!r}; expected 'score' or 'logit'."
        )
    if is_padding is not None and (
        is_padding.shape != (num_tokens,) or not is_padding.is_contiguous()
    ):
        raise ValueError(
            f"Expected contiguous 1D is_padding shape ({num_tokens},), "
            f"got {tuple(is_padding.shape)}."
        )

    topk_weights = torch.empty(
        (num_tokens, topk), dtype=torch.float32, device=logits.device
    )
    topk_ids = torch.empty((num_tokens, topk), dtype=torch.int32, device=logits.device)
    if num_tokens == 0:
        return topk_weights, topk_ids

    bitonic, num_warps = (True, 4) if num_tokens <= 256 else (False, 1)
    use_pdl, launch_kwargs = _pdl_kwargs()
    _fused_sigmoid_bias_topk_kernel[(num_tokens,)](
        logits,
        bias,
        topk_weights,
        topk_ids,
        logits if is_padding is None else is_padding,
        logits.stride(0),
        float(routed_scale),
        NUM_EXPERTS=num_experts,
        TOPK=topk,
        BIAS_ON_LOGITS=bias_on_logits,
        RENORMALIZE=renormalize,
        BLOCK_E=triton.next_power_of_2(num_experts),
        BLOCK_K=max(triton.next_power_of_2(topk), 2),
        BITONIC=bitonic,
        HAS_PADDING=is_padding is not None,
        USE_PDL=use_pdl,
        num_warps=num_warps,
        **launch_kwargs,
    )
    return topk_weights, topk_ids


# ---------------------------------------------------------------------------
# 5. True Sparse-MQA Prefill / Split-K Attention (BF16 & 528B Pow2 FP8 KV)
# ---------------------------------------------------------------------------


@triton.jit
def _sparse_mqa_online_softmax(qk, mask_h, mask_kv, e_max, e_sum):
    """Exact base-2 online softmax update with NaN-free empty-tile handling."""
    qk = tl.where(mask_h[:, None] & mask_kv[None, :], qk, -float("inf"))
    tile_max = tl.max(qk, axis=1)
    n_e_max = tl.maximum(tile_max, e_max)
    safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)
    re_scale = tl.exp2(e_max - safe_max)
    p = tl.where(
        mask_h[:, None] & mask_kv[None, :],
        tl.exp2(qk - safe_max[:, None]),
        0.0,
    )
    e_sum = e_sum * re_scale + tl.sum(p, axis=1)
    return p, re_scale, n_e_max, e_sum


@triton.jit
def _sparse_mqa_bf16_loop(
    q_ptr,
    k_ptr,
    v_ptr,
    indices_ptr,
    cur_q,
    cur_head,
    mask_h,
    split_start,
    loop_end,
    num_kv_slots,
    stride_q_token,
    stride_q_head,
    stride_k_slot,
    stride_v_slot,
    stride_indices_token,
    sm_scale_log2,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(
        q_ptr
        + cur_q * stride_q_token
        + cur_head[:, None] * stride_q_head
        + offs_d[None, :],
        mask=mask_h[:, None],
        other=0.0,
    )
    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, HEAD_DIM], dtype=tl.float32)

    idx_base = indices_ptr + cur_q * stride_indices_token
    for start in range(split_start, loop_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < loop_end
        indices = tl.load(idx_base + offs_n, mask=mask_n, other=-1).to(tl.int64)
        mask_kv = mask_n & (indices >= 0) & (indices < num_kv_slots)
        safe_idx = tl.where(mask_kv, indices, 0)

        # Load K coalesced as (BLOCK_N, HEAD_DIM) along stride-1 head dim, then transpose.
        k = tl.load(
            k_ptr + (safe_idx * stride_k_slot)[:, None] + offs_d[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        p, re_scale, e_max, e_sum = _sparse_mqa_online_softmax(
            qk, mask_h, mask_kv, e_max, e_sum
        )
        v = tl.load(
            v_ptr + (safe_idx * stride_v_slot)[:, None] + offs_d[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        )
        acc = acc * re_scale[:, None] + tl.dot(p.to(q.dtype), v)

    return acc, e_max, e_sum


@triton.jit
def _sparse_mqa_fp8_loop(
    q_ptr,
    k_fp8_ptr,
    v_fp8_ptr,
    scales_f32_ptr,
    indices_ptr,
    cur_q,
    cur_head,
    mask_h,
    split_start,
    loop_end,
    num_kv_slots,
    stride_q_token,
    stride_q_head,
    stride_k_slot,
    stride_v_slot,
    stride_scales_slot,
    stride_indices_token,
    sm_scale_log2,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    V_OFFSET: tl.constexpr,
    SCALE_OFFSET: tl.constexpr,
):
    """Block-128 pow2-scaled FP8 loop (both 528B packed and split K/V + scales)."""
    offs_g = tl.arange(0, GROUP_SIZE)
    q_base = q_ptr + cur_q * stride_q_token + cur_head[:, None] * stride_q_head
    q0 = (
        tl.load(q_base + offs_g[None, :], mask=mask_h[:, None], other=0.0).to(
            tl.float32
        )
        * sm_scale_log2
    ).to(q_ptr.dtype.element_ty)
    q1 = (
        tl.load(
            q_base + (GROUP_SIZE + offs_g)[None, :], mask=mask_h[:, None], other=0.0
        ).to(tl.float32)
        * sm_scale_log2
    ).to(q_ptr.dtype.element_ty)

    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_H, GROUP_SIZE], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, GROUP_SIZE], dtype=tl.float32)

    idx_base = indices_ptr + cur_q * stride_indices_token
    offs_s = tl.arange(0, 4)
    for start in range(split_start, loop_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < loop_end
        indices = tl.load(idx_base + offs_n, mask=mask_n, other=-1).to(tl.int64)
        mask_kv = mask_n & (indices >= 0) & (indices < num_kv_slots)
        safe_idx = tl.where(mask_kv, indices, 0)

        k_row = safe_idx * stride_k_slot
        v_row = safe_idx * stride_v_slot + V_OFFSET
        sc = tl.load(
            scales_f32_ptr
            + safe_idx[:, None] * stride_scales_slot
            + SCALE_OFFSET
            + offs_s[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        )
        sc_02, sc_13 = tl.split(tl.reshape(sc, [BLOCK_N, 2, 2]))
        sk0, sv0 = tl.split(sc_02)
        sk1, sv1 = tl.split(sc_13)

        # Load K0/K1 coalesced as (BLOCK_N, GROUP_SIZE) along stride-1 dim, then transpose.
        k0 = tl.load(
            k_fp8_ptr + k_row[:, None] + offs_g[None, :],
            mask=mask_kv[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(q0.dtype)
        k1 = tl.load(
            k_fp8_ptr + k_row[:, None] + (GROUP_SIZE + offs_g)[None, :],
            mask=mask_kv[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(q0.dtype)
        qk = (
            tl.dot(q0, tl.trans(k0)) * sk0[None, :]
            + tl.dot(q1, tl.trans(k1)) * sk1[None, :]
        )
        p, re_scale, e_max, e_sum = _sparse_mqa_online_softmax(
            qk, mask_h, mask_kv, e_max, e_sum
        )

        v0 = tl.load(
            v_fp8_ptr + v_row[:, None] + offs_g[None, :],
            mask=mask_kv[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(q0.dtype)
        v1 = tl.load(
            v_fp8_ptr + v_row[:, None] + (GROUP_SIZE + offs_g)[None, :],
            mask=mask_kv[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(q0.dtype)
        acc0 = acc0 * re_scale[:, None] + tl.dot((p * sv0[None, :]).to(q0.dtype), v0)
        acc1 = acc1 * re_scale[:, None] + tl.dot((p * sv1[None, :]).to(q0.dtype), v1)

    return acc0, acc1, e_max, e_sum


@triton.jit(do_not_specialize=["num_kv_slots", "h_q", "index_topk", "sm_scale_log2"])
def _sparse_mqa_bf16_final_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    indices_ptr,
    topk_length_ptr,
    out_ptr,
    num_kv_slots,
    h_q,
    index_topk,
    stride_q_token,
    stride_q_head,
    stride_k_slot,
    stride_v_slot,
    stride_indices_token,
    stride_out_token,
    stride_out_head,
    sm_scale_log2,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q

    loop_end = index_topk
    if HAS_TOPK_LENGTH:
        loop_end = tl.maximum(
            tl.minimum(tl.load(topk_length_ptr + cur_q).to(tl.int32), index_topk), 0
        )

    acc, _, e_sum = _sparse_mqa_bf16_loop(
        q_ptr,
        k_ptr,
        v_ptr,
        indices_ptr,
        cur_q,
        cur_head,
        mask_h,
        0,
        loop_end,
        num_kv_slots,
        stride_q_token,
        stride_q_head,
        stride_k_slot,
        stride_v_slot,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=HEAD_DIM,
    )
    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)
    offs_d = tl.arange(0, HEAD_DIM)
    out_vals = tl.where(has_valid[:, None], acc / e_sum_safe[:, None], 0.0).to(
        out_ptr.dtype.element_ty
    )
    tl.store(
        out_ptr
        + cur_q * stride_out_token
        + cur_head[:, None] * stride_out_head
        + offs_d[None, :],
        out_vals,
        mask=mask_h[:, None],
    )


@triton.jit(do_not_specialize=["num_kv_slots", "h_q", "index_topk", "sm_scale_log2"])
def _sparse_mqa_bf16_split_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    indices_ptr,
    topk_length_ptr,
    mid_out_ptr,
    mid_lse_ptr,
    num_kv_slots,
    h_q,
    index_topk,
    stride_q_token,
    stride_q_head,
    stride_k_slot,
    stride_v_slot,
    stride_indices_token,
    stride_mid_token,
    stride_mid_head,
    stride_mid_split,
    stride_mlse_token,
    stride_mlse_head,
    stride_mlse_split,
    sm_scale_log2,
    NUM_KV_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    split_id = tl.program_id(2)
    mask_h = cur_head < h_q

    eff_topk = index_topk
    if HAS_TOPK_LENGTH:
        eff_topk = tl.minimum(tl.load(topk_length_ptr + cur_q).to(tl.int32), index_topk)
    eff_topk = tl.maximum(eff_topk, 0)

    split_topk = tl.cdiv(eff_topk, NUM_KV_SPLITS)
    split_start = split_id * split_topk
    loop_end = tl.minimum(split_start + split_topk, eff_topk)

    acc, e_max, e_sum = _sparse_mqa_bf16_loop(
        q_ptr,
        k_ptr,
        v_ptr,
        indices_ptr,
        cur_q,
        cur_head,
        mask_h,
        split_start,
        loop_end,
        num_kv_slots,
        stride_q_token,
        stride_q_head,
        stride_k_slot,
        stride_v_slot,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=HEAD_DIM,
    )
    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)
    offs_d = tl.arange(0, HEAD_DIM)
    tl.store(
        mid_out_ptr
        + cur_q * stride_mid_token
        + cur_head[:, None] * stride_mid_head
        + split_id * stride_mid_split
        + offs_d[None, :],
        tl.where(has_valid[:, None], acc / e_sum_safe[:, None], 0.0).to(
            mid_out_ptr.dtype.element_ty
        ),
        mask=mask_h[:, None],
    )
    lse2 = tl.where(has_valid, e_max + tl.log2(e_sum_safe), -float("inf"))
    tl.store(
        mid_lse_ptr
        + cur_q * stride_mlse_token
        + cur_head * stride_mlse_head
        + split_id * stride_mlse_split,
        lse2,
        mask=mask_h,
    )


@triton.jit(do_not_specialize=["num_kv_slots", "h_q", "index_topk", "sm_scale_log2"])
def _sparse_mqa_fp8_final_kernel(
    q_ptr,
    k_fp8_ptr,
    v_fp8_ptr,
    scales_f32_ptr,
    indices_ptr,
    topk_length_ptr,
    out_ptr,
    num_kv_slots,
    h_q,
    index_topk,
    stride_q_token,
    stride_q_head,
    stride_k_slot,
    stride_v_slot,
    stride_scales_slot,
    stride_indices_token,
    stride_out_token,
    stride_out_head,
    sm_scale_log2,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    V_OFFSET: tl.constexpr,
    SCALE_OFFSET: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q

    loop_end = index_topk
    if HAS_TOPK_LENGTH:
        loop_end = tl.maximum(
            tl.minimum(tl.load(topk_length_ptr + cur_q).to(tl.int32), index_topk), 0
        )

    acc0, acc1, _, e_sum = _sparse_mqa_fp8_loop(
        q_ptr,
        k_fp8_ptr,
        v_fp8_ptr,
        scales_f32_ptr,
        indices_ptr,
        cur_q,
        cur_head,
        mask_h,
        0,
        loop_end,
        num_kv_slots,
        stride_q_token,
        stride_q_head,
        stride_k_slot,
        stride_v_slot,
        stride_scales_slot,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        GROUP_SIZE=GROUP_SIZE,
        V_OFFSET=V_OFFSET,
        SCALE_OFFSET=SCALE_OFFSET,
    )
    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)
    offs_g = tl.arange(0, GROUP_SIZE)
    out_base = out_ptr + cur_q * stride_out_token + cur_head[:, None] * stride_out_head
    tl.store(
        out_base + offs_g[None, :],
        tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0).to(
            out_ptr.dtype.element_ty
        ),
        mask=mask_h[:, None],
    )
    tl.store(
        out_base + (GROUP_SIZE + offs_g)[None, :],
        tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0).to(
            out_ptr.dtype.element_ty
        ),
        mask=mask_h[:, None],
    )


@triton.jit(do_not_specialize=["num_kv_slots", "h_q", "index_topk", "sm_scale_log2"])
def _sparse_mqa_fp8_split_kernel(
    q_ptr,
    k_fp8_ptr,
    v_fp8_ptr,
    scales_f32_ptr,
    indices_ptr,
    topk_length_ptr,
    mid_out_ptr,
    mid_lse_ptr,
    num_kv_slots,
    h_q,
    index_topk,
    stride_q_token,
    stride_q_head,
    stride_k_slot,
    stride_v_slot,
    stride_scales_slot,
    stride_indices_token,
    stride_mid_token,
    stride_mid_head,
    stride_mid_split,
    stride_mlse_token,
    stride_mlse_head,
    stride_mlse_split,
    sm_scale_log2,
    NUM_KV_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    V_OFFSET: tl.constexpr,
    SCALE_OFFSET: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    split_id = tl.program_id(2)
    mask_h = cur_head < h_q

    eff_topk = index_topk
    if HAS_TOPK_LENGTH:
        eff_topk = tl.minimum(tl.load(topk_length_ptr + cur_q).to(tl.int32), index_topk)
    eff_topk = tl.maximum(eff_topk, 0)

    split_topk = tl.cdiv(eff_topk, NUM_KV_SPLITS)
    split_start = split_id * split_topk
    loop_end = tl.minimum(split_start + split_topk, eff_topk)

    acc0, acc1, e_max, e_sum = _sparse_mqa_fp8_loop(
        q_ptr,
        k_fp8_ptr,
        v_fp8_ptr,
        scales_f32_ptr,
        indices_ptr,
        cur_q,
        cur_head,
        mask_h,
        split_start,
        loop_end,
        num_kv_slots,
        stride_q_token,
        stride_q_head,
        stride_k_slot,
        stride_v_slot,
        stride_scales_slot,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        GROUP_SIZE=GROUP_SIZE,
        V_OFFSET=V_OFFSET,
        SCALE_OFFSET=SCALE_OFFSET,
    )
    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)
    offs_g = tl.arange(0, GROUP_SIZE)
    mid_base = (
        mid_out_ptr
        + cur_q * stride_mid_token
        + cur_head[:, None] * stride_mid_head
        + split_id * stride_mid_split
    )
    tl.store(
        mid_base + offs_g[None, :],
        tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0).to(
            mid_out_ptr.dtype.element_ty
        ),
        mask=mask_h[:, None],
    )
    tl.store(
        mid_base + (GROUP_SIZE + offs_g)[None, :],
        tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0).to(
            mid_out_ptr.dtype.element_ty
        ),
        mask=mask_h[:, None],
    )
    lse2 = tl.where(has_valid, e_max + tl.log2(e_sum_safe), -float("inf"))
    tl.store(
        mid_lse_ptr
        + cur_q * stride_mlse_token
        + cur_head * stride_mlse_head
        + split_id * stride_mlse_split,
        lse2,
        mask=mask_h,
    )


@triton.jit
def _sparse_mqa_merge_kernel(
    mid_out_ptr,
    mid_lse_ptr,
    out_ptr,
    stride_mid_token,
    stride_mid_head,
    stride_mid_split,
    stride_mlse_token,
    stride_mlse_head,
    stride_mlse_split,
    stride_out_token,
    stride_out_head,
    NUM_KV_SPLITS: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    cur_q = tl.program_id(0).to(tl.int64)
    cur_h = tl.program_id(1).to(tl.int64)
    offs_dv = tl.program_id(2) * BLOCK_DV + tl.arange(0, BLOCK_DV)
    offs_s = tl.arange(0, NUM_KV_SPLITS)

    lse2 = tl.load(
        mid_lse_ptr
        + cur_q * stride_mlse_token
        + cur_h * stride_mlse_head
        + offs_s * stride_mlse_split
    )
    max_lse = tl.max(lse2, axis=0)
    safe_max = tl.where(max_lse == -float("inf"), 0.0, max_lse)
    w = tl.exp2(lse2 - safe_max)
    w_sum = tl.sum(w, axis=0)
    inv_sum = tl.where(w_sum > 0.0, 1.0 / w_sum, 0.0)
    w_norm = w * inv_sum

    mid = tl.load(
        mid_out_ptr
        + cur_q * stride_mid_token
        + cur_h * stride_mid_head
        + offs_s[:, None] * stride_mid_split
        + offs_dv[None, :]
    ).to(tl.float32)
    acc = tl.sum(w_norm[:, None] * mid, axis=0)
    tl.store(
        out_ptr + cur_q * stride_out_token + cur_h * stride_out_head + offs_dv,
        acc.to(out_ptr.dtype.element_ty),
    )


@functools.lru_cache(maxsize=32)
def _device_sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@functools.lru_cache(maxsize=256)
def _choose_sparse_mqa_splits(
    num_tokens: int,
    num_head_groups: int,
    index_topk: int,
    sm_count: int,
    is_fp8: bool = False,
) -> int:
    baseline = num_tokens * num_head_groups
    if baseline <= 0 or index_topk <= _SPARSE_MQA_MIN_TOPK_PER_SPLIT:
        return 1
    if is_fp8 and baseline >= 512:
        return 1
    max_useful = min(
        triton.next_power_of_2(max(1, index_topk // _SPARSE_MQA_MIN_TOPK_PER_SPLIT)),
        _SPARSE_MQA_MAX_SPLITS,
    )
    if is_fp8 and baseline >= 32:
        # Target ~1024-2048 CTAs for high-batch verify/decode so Blackwell
        # hides scattered FP8 KV latency across waves without tail bloat.
        target_ctas = 8 * sm_count if baseline >= 128 else 6 * sm_count
        num_splits = 1
        while (
            num_splits < max_useful
            and baseline * num_splits < target_ctas
            and index_topk // (num_splits * 2) >= _SPARSE_MQA_MIN_TOPK_PER_EXTRA_SPLIT
        ):
            num_splits *= 2
        return num_splits
    num_splits = 1
    while num_splits < max_useful and (
        baseline * num_splits < sm_count
        or (
            baseline * num_splits < 2 * sm_count
            and index_topk // num_splits > _SPARSE_MQA_MIN_TOPK_PER_EXTRA_SPLIT
        )
    ):
        num_splits *= 2
    return num_splits


def sparse_mqa_prefill_triton(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: Optional[torch.Tensor],
    indices: torch.Tensor,
    sm_scale: Optional[float] = None,
    *,
    topk_length: Optional[torch.Tensor] = None,
    kv_scales: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    """Triton causal sparse-MQA attention over top-k selected KV cache slots.

    Supports four KV cache layouts (all ``n_kv_heads=1, head_dim=256``):
    1. Separate BF16/FP16 ``k_cache`` and ``v_cache`` of shape
       ``(num_slots, 256)`` or ``(num_slots, 1, 256)`` (SGLang live pool).
    2. Packed BF16/FP16 ``k_cache`` of shape ``(num_slots, 512)`` or
       ``(num_slots, 1, 512)`` with ``v_cache=None``.
    3. 528-byte pow2-scale FP8 ``k_cache`` (``uint8``) of shape
       ``(num_slots, 528)`` or ``(num_slots, 1, 528)`` with ``v_cache=None``,
       holding ``[K0(128)|K1(128)|V0(128)|V1(128)|4x fp32 scales]``.
    4. Separate FP8 ``k_cache`` and ``v_cache`` (``float8_e4m3fn``,
       ``(num_slots, 1, 256)`` or ``(num_slots, 256)``) paired with
       ``kv_scales`` (``float32``, ``(num_slots, 4)`` holding
       ``[sk0, sk1, sv0, sv1]``).

    ``indices`` has shape ``(S_q, topk)`` or ``(S_q, 1, topk)`` containing flat
    KV slot indices (``< 0`` or ``>= num_slots`` safely masked out). Optional
    ``topk_length`` ``(S_q,)`` bounds per-row causal/valid slot count.
    """
    if q.ndim != 3 or q.stride(-1) != 1:
        raise ValueError(
            f"Expected 3D last-dim contiguous q (S_q, H_q, 256), got "
            f"shape={tuple(q.shape)}, stride={q.stride()}."
        )
    s_q, h_q, head_dim = q.shape
    if head_dim != _SPARSE_MQA_HEAD_DIM:
        raise ValueError(f"Expected head_dim={_SPARSE_MQA_HEAD_DIM}, got {head_dim}.")
    if not (1 <= h_q <= _SPARSE_MQA_MAX_HEADS):
        raise ValueError(
            f"Expected 1 <= H_q <= {_SPARSE_MQA_MAX_HEADS}, got H_q={h_q}."
        )
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"Expected bf16/fp16 q, got {q.dtype}.")

    if indices.ndim == 3:
        if indices.shape[1] != 1:
            raise ValueError(
                f"Expected 3D indices shape ({s_q}, 1, K), got {tuple(indices.shape)}."
            )
        indices_2d = indices.squeeze(1)
    elif indices.ndim == 2:
        indices_2d = indices
    else:
        raise ValueError(
            f"Expected 2D or 3D indices, got shape={tuple(indices.shape)}."
        )
    if indices_2d.shape[0] != s_q or indices_2d.stride(-1) != 1:
        raise ValueError(
            f"Expected last-dim contiguous indices ({s_q}, K), got "
            f"shape={tuple(indices_2d.shape)}, stride={indices_2d.stride()}."
        )
    index_topk = indices_2d.shape[1]

    if topk_length is not None and (
        topk_length.ndim != 1
        or topk_length.shape[0] != s_q
        or topk_length.stride(-1) != 1
    ):
        raise ValueError(
            f"Expected contiguous 1D topk_length ({s_q},), got "
            f"shape={tuple(topk_length.shape)}, stride={topk_length.stride()}."
        )

    def _normalize_kv(t: torch.Tensor, name: str) -> torch.Tensor:
        if t.ndim == 3:
            if t.shape[1] != 1:
                raise ValueError(
                    f"Expected MQA {name}.shape[1]==1, got {tuple(t.shape)}."
                )
            t = t.squeeze(1)
        elif t.ndim != 2:
            raise ValueError(f"Expected 2D/3D {name}, got shape={tuple(t.shape)}.")
        if t.stride(-1) != 1:
            raise ValueError(
                f"Expected last-dim contiguous {name}, got stride={t.stride()}."
            )
        return t

    k_2d = _normalize_kv(k_cache, "k_cache")
    num_kv_slots = k_2d.shape[0]
    is_packed_fp8 = v_cache is None and k_2d.dtype == torch.uint8
    is_split_fp8 = v_cache is not None and k_2d.dtype == torch.float8_e4m3fn
    is_fp8 = is_packed_fp8 or is_split_fp8
    if is_packed_fp8:
        if k_2d.shape[1] != _SPARSE_MQA_FP8_ROW_BYTES:
            raise ValueError(
                f"Expected 528-byte uint8 FP8 KV rows, got shape={tuple(k_2d.shape)}."
            )
        if k_2d.data_ptr() % 4 != 0 or k_2d.stride(0) % 4 != 0:
            raise ValueError(
                f"FP8 KV cache must be 4-byte aligned, got ptr%4={k_2d.data_ptr() % 4}, "
                f"stride(0)={k_2d.stride(0)}."
            )
        k_fp8_arg = k_2d.view(torch.float8_e4m3fn)
        v_fp8_arg = k_fp8_arg
        scales_arg = k_2d.view(torch.float32)
        stride_k_fp8 = k_2d.stride(0)
        stride_v_fp8 = k_2d.stride(0)
        stride_scales = k_2d.stride(0) // 4
        v_offset = 2 * _SPARSE_MQA_FP8_GROUP
        scale_offset = _SPARSE_MQA_FP8_GROUP
        v_2d = None
    elif is_split_fp8:
        v_2d = _normalize_kv(v_cache, "v_cache")
        if (
            v_2d.dtype != torch.float8_e4m3fn
            or k_2d.shape[1] != _SPARSE_MQA_HEAD_DIM
            or v_2d.shape != (num_kv_slots, _SPARSE_MQA_HEAD_DIM)
        ):
            raise ValueError(
                f"Expected float8_e4m3fn k_cache/v_cache ({num_kv_slots}, {_SPARSE_MQA_HEAD_DIM}), "
                f"got k={k_2d.dtype}{tuple(k_2d.shape)}, v={v_2d.dtype}{tuple(v_2d.shape)}."
            )
        if (
            kv_scales is None
            or kv_scales.ndim != 2
            or kv_scales.dtype != torch.float32
            or kv_scales.shape != (num_kv_slots, 4)
            or kv_scales.stride(-1) != 1
        ):
            raise ValueError(
                f"Split FP8 sparse_mqa requires contiguous float32 kv_scales "
                f"({num_kv_slots}, 4), got {None if kv_scales is None else (kv_scales.dtype, tuple(kv_scales.shape), kv_scales.stride())}."
            )
        k_fp8_arg = k_2d
        v_fp8_arg = v_2d
        scales_arg = kv_scales
        stride_k_fp8 = k_2d.stride(0)
        stride_v_fp8 = v_2d.stride(0)
        stride_scales = kv_scales.stride(0)
        v_offset = 0
        scale_offset = 0
    elif v_cache is None:
        if k_2d.dtype != q.dtype or k_2d.shape[1] != 2 * _SPARSE_MQA_HEAD_DIM:
            raise ValueError(
                f"Expected packed {q.dtype} KV (N, {2 * _SPARSE_MQA_HEAD_DIM}), "
                f"got {k_2d.dtype} {tuple(k_2d.shape)}."
            )
        v_2d = k_2d[:, _SPARSE_MQA_HEAD_DIM:]
        k_2d = k_2d[:, :_SPARSE_MQA_HEAD_DIM]
    else:
        v_2d = _normalize_kv(v_cache, "v_cache")
        if (
            k_2d.dtype != q.dtype
            or v_2d.dtype != q.dtype
            or k_2d.shape[1] != _SPARSE_MQA_HEAD_DIM
            or v_2d.shape != (num_kv_slots, _SPARSE_MQA_HEAD_DIM)
        ):
            raise ValueError(
                f"Expected {q.dtype} k_cache/v_cache ({num_kv_slots}, {_SPARSE_MQA_HEAD_DIM}), "
                f"got k={k_2d.dtype}{tuple(k_2d.shape)}, v={v_2d.dtype}{tuple(v_2d.shape)}."
            )

    if out is None:
        out = torch.empty(
            (s_q, h_q, _SPARSE_MQA_HEAD_DIM), dtype=q.dtype, device=q.device
        )
    elif (
        out.shape != (s_q, h_q, _SPARSE_MQA_HEAD_DIM)
        or out.dtype != q.dtype
        or out.stride(-1) != 1
    ):
        raise ValueError(
            f"Expected last-dim contiguous out ({s_q}, {h_q}, {_SPARSE_MQA_HEAD_DIM}) "
            f"of dtype {q.dtype}, got {out.dtype} {tuple(out.shape)} stride={out.stride()}."
        )

    if s_q == 0:
        return out
    if index_topk == 0:
        out.zero_()
        return out

    if sm_scale is None:
        sm_scale = _SPARSE_MQA_HEAD_DIM**-0.5
    sm_scale_log2 = float(sm_scale) * _LOG2E

    block_h = min(64, max(16, triton.next_power_of_2(h_q)))
    num_head_groups = triton.cdiv(h_q, block_h)
    if num_splits is None or num_splits <= 0:
        dev_idx = (
            q.device.index
            if q.device.index is not None
            else torch.cuda.current_device()
        )
        num_splits = _choose_sparse_mqa_splits(
            s_q, num_head_groups, index_topk, _device_sm_count(dev_idx), is_fp8
        )
    else:
        num_splits = min(triton.next_power_of_2(num_splits), _SPARSE_MQA_MAX_SPLITS)

    has_topk_len = topk_length is not None
    topk_len_arg = topk_length if topk_length is not None else q
    num_warps = (
        8 if (block_h > 32 or (is_fp8 and s_q == 16 and num_splits == 16)) else 4
    )
    fp8_num_stages = 3 if s_q >= 32 else 2
    use_pdl, launch_kwargs = _pdl_kwargs()

    if num_splits == 1:
        grid = (s_q, num_head_groups)
        if is_fp8:
            _sparse_mqa_fp8_final_kernel[grid](
                q,
                k_fp8_arg,
                v_fp8_arg,
                scales_arg,
                indices_2d,
                topk_len_arg,
                out,
                num_kv_slots,
                h_q,
                index_topk,
                q.stride(0),
                q.stride(1),
                stride_k_fp8,
                stride_v_fp8,
                stride_scales,
                indices_2d.stride(0),
                out.stride(0),
                out.stride(1),
                sm_scale_log2,
                BLOCK_H=block_h,
                BLOCK_N=_SPARSE_MQA_BLOCK_N,
                GROUP_SIZE=_SPARSE_MQA_FP8_GROUP,
                V_OFFSET=v_offset,
                SCALE_OFFSET=scale_offset,
                HAS_TOPK_LENGTH=has_topk_len,
                USE_PDL=use_pdl,
                num_warps=num_warps,
                num_stages=fp8_num_stages,
                **launch_kwargs,
            )
        else:
            assert v_2d is not None
            _sparse_mqa_bf16_final_kernel[grid](
                q,
                k_2d,
                v_2d,
                indices_2d,
                topk_len_arg,
                out,
                num_kv_slots,
                h_q,
                index_topk,
                q.stride(0),
                q.stride(1),
                k_2d.stride(0),
                v_2d.stride(0),
                indices_2d.stride(0),
                out.stride(0),
                out.stride(1),
                sm_scale_log2,
                BLOCK_H=block_h,
                BLOCK_N=_SPARSE_MQA_BLOCK_N,
                HEAD_DIM=_SPARSE_MQA_HEAD_DIM,
                HAS_TOPK_LENGTH=has_topk_len,
                USE_PDL=use_pdl,
                num_warps=num_warps,
                num_stages=2,
                **launch_kwargs,
            )
        return out

    mid_out = torch.empty(
        (s_q, h_q, num_splits, _SPARSE_MQA_HEAD_DIM),
        dtype=q.dtype,
        device=q.device,
    )
    mid_lse = torch.empty((s_q, h_q, num_splits), dtype=torch.float32, device=q.device)
    split_topk = max(1, index_topk // num_splits)
    split_block_n = (
        32 if (split_topk <= 32 or (is_fp8 and s_q >= 32)) else _SPARSE_MQA_BLOCK_N
    )
    split_grid = (s_q, num_head_groups, num_splits)
    if is_fp8:
        _sparse_mqa_fp8_split_kernel[split_grid](
            q,
            k_fp8_arg,
            v_fp8_arg,
            scales_arg,
            indices_2d,
            topk_len_arg,
            mid_out,
            mid_lse,
            num_kv_slots,
            h_q,
            index_topk,
            q.stride(0),
            q.stride(1),
            stride_k_fp8,
            stride_v_fp8,
            stride_scales,
            indices_2d.stride(0),
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2),
            mid_lse.stride(0),
            mid_lse.stride(1),
            mid_lse.stride(2),
            sm_scale_log2,
            NUM_KV_SPLITS=num_splits,
            BLOCK_H=block_h,
            BLOCK_N=split_block_n,
            GROUP_SIZE=_SPARSE_MQA_FP8_GROUP,
            V_OFFSET=v_offset,
            SCALE_OFFSET=scale_offset,
            HAS_TOPK_LENGTH=has_topk_len,
            USE_PDL=use_pdl,
            num_warps=num_warps,
            num_stages=fp8_num_stages,
            **launch_kwargs,
        )
    else:
        assert v_2d is not None
        _sparse_mqa_bf16_split_kernel[split_grid](
            q,
            k_2d,
            v_2d,
            indices_2d,
            topk_len_arg,
            mid_out,
            mid_lse,
            num_kv_slots,
            h_q,
            index_topk,
            q.stride(0),
            q.stride(1),
            k_2d.stride(0),
            v_2d.stride(0),
            indices_2d.stride(0),
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2),
            mid_lse.stride(0),
            mid_lse.stride(1),
            mid_lse.stride(2),
            sm_scale_log2,
            NUM_KV_SPLITS=num_splits,
            BLOCK_H=block_h,
            BLOCK_N=split_block_n,
            HEAD_DIM=_SPARSE_MQA_HEAD_DIM,
            HAS_TOPK_LENGTH=has_topk_len,
            USE_PDL=use_pdl,
            num_warps=num_warps,
            num_stages=2,
            **launch_kwargs,
        )

    merge_dv = 64 if s_q * h_q <= 64 else _SPARSE_MQA_MERGE_DV
    num_dv_tiles = _SPARSE_MQA_HEAD_DIM // merge_dv
    _sparse_mqa_merge_kernel[(s_q, h_q, num_dv_tiles)](
        mid_out,
        mid_lse,
        out,
        mid_out.stride(0),
        mid_out.stride(1),
        mid_out.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        out.stride(0),
        out.stride(1),
        NUM_KV_SPLITS=num_splits,
        BLOCK_DV=merge_dv,
        USE_PDL=use_pdl,
        num_warps=2,
        **launch_kwargs,
    )
    return out


# ---------------------------------------------------------------------------
# 5b. Block-128 Pow2-Scaled FP8 KV Cache Store & Gather-Dequant Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _fused_store_fp8_kv_block128_kernel(
    k_ptr,
    v_ptr,
    loc_ptr,
    k_cache_ptr,
    v_cache_ptr,
    scales_ptr,
    num_tokens,
    num_slots,
    stride_k_in,
    stride_v_in,
    stride_k_cache,
    stride_v_cache,
    stride_scales,
    amax_floor,
    GROUP_SIZE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_r = rows < num_tokens
    slot = tl.load(loc_ptr + rows, mask=mask_r, other=-1).to(tl.int64)
    valid = mask_r & (slot >= 0) & (slot < num_slots)
    safe_slot = tl.where(valid, slot, 0)

    cols = tl.arange(0, GROUP_SIZE)
    k_src = k_ptr + rows[:, None] * stride_k_in
    v_src = v_ptr + rows[:, None] * stride_v_in
    k_dst = k_cache_ptr + safe_slot[:, None] * stride_k_cache
    v_dst = v_cache_ptr + safe_slot[:, None] * stride_v_cache

    k0 = tl.load(k_src + cols[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    sk0, inv_sk0 = _ue8m0_pow2_scale(tl.max(tl.abs(k0), axis=1), amax_floor, FP8_MAX)
    tl.store(
        k_dst + cols[None, :],
        tl.clamp(k0 * inv_sk0[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv),
        mask=valid[:, None],
    )

    k1 = tl.load(
        k_src + (GROUP_SIZE + cols)[None, :], mask=valid[:, None], other=0.0
    ).to(tl.float32)
    sk1, inv_sk1 = _ue8m0_pow2_scale(tl.max(tl.abs(k1), axis=1), amax_floor, FP8_MAX)
    tl.store(
        k_dst + (GROUP_SIZE + cols)[None, :],
        tl.clamp(k1 * inv_sk1[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv),
        mask=valid[:, None],
    )

    v0 = tl.load(v_src + cols[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    sv0, inv_sv0 = _ue8m0_pow2_scale(tl.max(tl.abs(v0), axis=1), amax_floor, FP8_MAX)
    tl.store(
        v_dst + cols[None, :],
        tl.clamp(v0 * inv_sv0[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv),
        mask=valid[:, None],
    )

    v1 = tl.load(
        v_src + (GROUP_SIZE + cols)[None, :], mask=valid[:, None], other=0.0
    ).to(tl.float32)
    sv1, inv_sv1 = _ue8m0_pow2_scale(tl.max(tl.abs(v1), axis=1), amax_floor, FP8_MAX)
    tl.store(
        v_dst + (GROUP_SIZE + cols)[None, :],
        tl.clamp(v1 * inv_sv1[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv),
        mask=valid[:, None],
    )

    # Single vectorized 16-byte store of [sk0, sk1, sv0, sv1] per slot.
    sc_4 = tl.reshape(tl.join(tl.join(sk0, sv0), tl.join(sk1, sv1)), [BLOCK_M, 4])
    offs_s = tl.arange(0, 4)
    tl.store(
        scales_ptr + safe_slot[:, None] * stride_scales + offs_s[None, :],
        sc_4,
        mask=valid[:, None],
    )


def fused_store_fp8_kv_block128(
    k: torch.Tensor,
    v: torch.Tensor,
    loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_scales: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> None:
    """Quantize BF16/FP16 MQA K/V (`head_dim=256`) with per-128 UE8M0 pow2 scales
    and scatter into split FP8 `k_cache`/`v_cache` + `kv_scales` (`[N, 4]`)."""
    if not math.isfinite(scale_floor) or scale_floor < 0.0:
        raise ValueError(
            f"scale_floor must be finite and non-negative, got {scale_floor!r}."
        )
    k_2d = k.reshape(-1, _SPARSE_MQA_HEAD_DIM)
    v_2d = v.reshape(-1, _SPARSE_MQA_HEAD_DIM)
    if k_2d.stride(-1) != 1:
        k_2d = k_2d.contiguous()
    if v_2d.stride(-1) != 1:
        v_2d = v_2d.contiguous()
    loc_1d = loc.reshape(-1)
    num_tokens = loc_1d.shape[0]
    if k_2d.shape[0] != num_tokens or v_2d.shape[0] != num_tokens:
        raise ValueError(
            f"Token count mismatch: loc={num_tokens}, k={k_2d.shape[0]}, v={v_2d.shape[0]}."
        )
    k_buf = k_cache.squeeze(1) if k_cache.ndim == 3 else k_cache
    v_buf = v_cache.squeeze(1) if v_cache.ndim == 3 else v_cache
    num_slots = k_buf.shape[0]
    if (
        k_buf.dtype != torch.float8_e4m3fn
        or v_buf.dtype != torch.float8_e4m3fn
        or k_buf.shape != (num_slots, _SPARSE_MQA_HEAD_DIM)
        or v_buf.shape != (num_slots, _SPARSE_MQA_HEAD_DIM)
        or k_buf.stride(-1) != 1
        or v_buf.stride(-1) != 1
    ):
        raise ValueError(
            f"Expected float8_e4m3fn k_cache/v_cache ({num_slots}, {_SPARSE_MQA_HEAD_DIM}), "
            f"got k={k_buf.dtype}{tuple(k_buf.shape)}, v={v_buf.dtype}{tuple(v_buf.shape)}."
        )
    if (
        kv_scales.ndim != 2
        or kv_scales.dtype != torch.float32
        or kv_scales.shape != (num_slots, 4)
        or kv_scales.stride(-1) != 1
    ):
        raise ValueError(
            f"Expected contiguous float32 kv_scales ({num_slots}, 4), "
            f"got {kv_scales.dtype} {tuple(kv_scales.shape)} stride={kv_scales.stride()}."
        )
    if num_tokens == 0:
        return
    if num_tokens >= 1024:
        block_m, num_warps = 8, 2
    elif num_tokens >= 16:
        block_m, num_warps = 4, 4
    else:
        block_m, num_warps = 1, 4
    use_pdl, launch_kwargs = _pdl_kwargs()
    _fused_store_fp8_kv_block128_kernel[(triton.cdiv(num_tokens, block_m),)](
        k_2d,
        v_2d,
        loc_1d,
        k_buf,
        v_buf,
        kv_scales,
        num_tokens,
        num_slots,
        k_2d.stride(0),
        v_2d.stride(0),
        k_buf.stride(0),
        v_buf.stride(0),
        kv_scales.stride(0),
        _FP8_E4M3_MAX * float(scale_floor),
        GROUP_SIZE=_SPARSE_MQA_FP8_GROUP,
        FP8_MAX=_FP8_E4M3_MAX,
        BLOCK_M=block_m,
        USE_PDL=use_pdl,
        num_warps=num_warps,
        **launch_kwargs,
    )


@triton.jit
def _gather_dequant_fp8_kv_block128_kernel(
    k_cache_ptr,
    v_cache_ptr,
    scales_ptr,
    slots_ptr,
    out_k_ptr,
    out_v_ptr,
    num_rows,
    num_slots,
    stride_k_cache,
    stride_v_cache,
    stride_scales,
    stride_out_k,
    stride_out_v,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_r = rows < num_rows
    slot = tl.load(slots_ptr + rows, mask=mask_r, other=-1).to(tl.int64)
    valid = mask_r & (slot >= 0) & (slot < num_slots)
    safe_slot = tl.where(valid, slot, 0)

    offs_s = tl.arange(0, 4)
    sc = tl.load(
        scales_ptr + safe_slot[:, None] * stride_scales + offs_s[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    sc_02, sc_13 = tl.split(tl.reshape(sc, [BLOCK_M, 2, 2]))
    sk0, sv0 = tl.split(sc_02)
    sk1, sv1 = tl.split(sc_13)

    cols = tl.arange(0, GROUP_SIZE)
    k_src = k_cache_ptr + safe_slot[:, None] * stride_k_cache
    v_src = v_cache_ptr + safe_slot[:, None] * stride_v_cache
    out_k_dst = out_k_ptr + rows[:, None] * stride_out_k
    out_v_dst = out_v_ptr + rows[:, None] * stride_out_v

    k0 = (
        tl.load(k_src + cols[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        * sk0[:, None]
    )
    k1 = (
        tl.load(
            k_src + (GROUP_SIZE + cols)[None, :], mask=valid[:, None], other=0.0
        ).to(tl.float32)
        * sk1[:, None]
    )
    v0 = (
        tl.load(v_src + cols[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        * sv0[:, None]
    )
    v1 = (
        tl.load(
            v_src + (GROUP_SIZE + cols)[None, :], mask=valid[:, None], other=0.0
        ).to(tl.float32)
        * sv1[:, None]
    )

    tl.store(
        out_k_dst + cols[None, :],
        k0.to(out_k_ptr.dtype.element_ty),
        mask=mask_r[:, None],
    )
    tl.store(
        out_k_dst + (GROUP_SIZE + cols)[None, :],
        k1.to(out_k_ptr.dtype.element_ty),
        mask=mask_r[:, None],
    )
    tl.store(
        out_v_dst + cols[None, :],
        v0.to(out_v_ptr.dtype.element_ty),
        mask=mask_r[:, None],
    )
    tl.store(
        out_v_dst + (GROUP_SIZE + cols)[None, :],
        v1.to(out_v_ptr.dtype.element_ty),
        mask=mask_r[:, None],
    )


def gather_dequant_fp8_kv_block128(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_scales: torch.Tensor,
    slots: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    out_k: Optional[torch.Tensor] = None,
    out_v: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather and exactly dequantize block-128 pow2-scaled FP8 KV rows into
    contiguous `(num_rows, 1, 256)` BF16/FP16 K and V tensors."""
    slots_1d = slots.reshape(-1)
    if slots_1d.stride(-1) != 1:
        slots_1d = slots_1d.contiguous()
    num_rows = slots_1d.shape[0]
    k_buf = k_cache.squeeze(1) if k_cache.ndim == 3 else k_cache
    v_buf = v_cache.squeeze(1) if v_cache.ndim == 3 else v_cache
    num_slots = k_buf.shape[0]
    if out_k is None:
        out_k = torch.empty(
            (num_rows, 1, _SPARSE_MQA_HEAD_DIM), dtype=out_dtype, device=k_buf.device
        )
    if out_v is None:
        out_v = torch.empty(
            (num_rows, 1, _SPARSE_MQA_HEAD_DIM), dtype=out_dtype, device=v_buf.device
        )
    if num_rows == 0:
        return out_k, out_v
    out_k_2d = out_k.view(num_rows, _SPARSE_MQA_HEAD_DIM)
    out_v_2d = out_v.view(num_rows, _SPARSE_MQA_HEAD_DIM)
    block_m = 8
    num_warps = 2 if num_rows >= 32768 else 4
    use_pdl, launch_kwargs = _pdl_kwargs()
    _gather_dequant_fp8_kv_block128_kernel[(triton.cdiv(num_rows, block_m),)](
        k_buf,
        v_buf,
        kv_scales,
        slots_1d,
        out_k_2d,
        out_v_2d,
        num_rows,
        num_slots,
        k_buf.stride(0),
        v_buf.stride(0),
        kv_scales.stride(0),
        out_k_2d.stride(0),
        out_v_2d.stride(0),
        GROUP_SIZE=_SPARSE_MQA_FP8_GROUP,
        BLOCK_M=block_m,
        USE_PDL=use_pdl,
        num_warps=num_warps,
        **launch_kwargs,
    )
    return out_k, out_v


# ---------------------------------------------------------------------------
# 6. Fused GDP Decode / Verify Prep Kernel (with PDL)
# ---------------------------------------------------------------------------


class GdpDecodePrepOutput(NamedTuple):
    """Contiguous outputs ready for FlashInfer Cake GDP and RMSNormGated."""

    q: torch.Tensor  # (T, H, K_d)
    k: torch.Tensor  # (T, n, H, K_d)
    v: torch.Tensor  # (T, n, H, V_d)
    z: torch.Tensor  # (T, H * V_d)
    a: torch.Tensor  # (T, H)
    b: torch.Tensor  # (T, n * H)


@triton.jit
def _store_gdp_conv_split(
    val,
    c,
    m,
    tok,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    V_ALL: tl.constexpr,
    K_ALL: tl.constexpr,
    Q_DIM: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
    HEAD_K_DIM: tl.constexpr,
    HEAD_V_DIM: tl.constexpr,
    IS_HEAD_MAJOR: tl.constexpr,
) -> None:
    """Scatter `[V_all | K_all | Q]` channels directly into contiguous `(v, k, q)`."""
    is_v = c < V_ALL
    is_k = (c >= V_ALL) & (c < V_ALL + K_ALL)
    is_q = c >= V_ALL + K_ALL

    vc = tl.where(is_v, c, 0)
    kc = tl.where(is_k, c - V_ALL, 0)
    qc = tl.where(is_q, c - V_ALL - K_ALL, 0)

    if IS_HEAD_MAJOR:
        # [H, n, d] -> [n, H, d]
        v_off = (
            ((vc // HEAD_V_DIM) % NUM_HOUSEHOLDER) * (NUM_HEADS * HEAD_V_DIM)
            + (vc // (NUM_HOUSEHOLDER * HEAD_V_DIM)) * HEAD_V_DIM
            + (vc % HEAD_V_DIM)
        )
        k_off = (
            ((kc // HEAD_K_DIM) % NUM_HOUSEHOLDER) * (NUM_HEADS * HEAD_K_DIM)
            + (kc // (NUM_HOUSEHOLDER * HEAD_K_DIM)) * HEAD_K_DIM
            + (kc % HEAD_K_DIM)
        )
    else:
        v_off = vc
        k_off = kc

    tl.store(v_out_ptr + tok * V_ALL + v_off, val, mask=m & is_v)
    tl.store(k_out_ptr + tok * K_ALL + k_off, val, mask=m & is_k)
    tl.store(q_out_ptr + tok * Q_DIM + qc, val, mask=m & is_q)


@triton.jit
def _fused_gdp_decode_prep_kernel(
    proj_ptr,
    stride_proj_tok,
    conv_state_ptr,
    stride_cs_seq,
    stride_cs_dim,
    stride_cs_tok,
    conv_weight_ptr,
    cache_indices_ptr,
    inter_ptr,
    stride_inter_seq,
    stride_inter_step,
    stride_inter_dim,
    stride_inter_win,
    inter_indices_ptr,
    a_upper_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    z_out_ptr,
    a_out_ptr,
    b_out_ptr,
    VALUE_DIM: tl.constexpr,
    CONV_DIM: tl.constexpr,
    V_ALL: tl.constexpr,
    K_ALL: tl.constexpr,
    Q_DIM: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
    HEAD_K_DIM: tl.constexpr,
    HEAD_V_DIM: tl.constexpr,
    SEQLEN: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NUM_CONV_BLOCKS: tl.constexpr,
    NUM_Z_BLOCKS: tl.constexpr,
    BLOCK_AB: tl.constexpr,
    HAS_A_UPPER: tl.constexpr,
    HAS_INTER: tl.constexpr,
    DEDUP_INTER: tl.constexpr,
    IS_HEAD_MAJOR: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    seq = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    tok_base = seq * SEQLEN

    if block < NUM_CONV_BLOCKS:
        c = block * BLOCK_C + tl.arange(0, BLOCK_C)
        m = c < CONV_DIM
        # Prefetch depthwise conv weights before gdc_wait (independent of in_proj).
        wt = tl.load(
            conv_weight_ptr + c[:, None] * 4 + tl.arange(0, 4)[None, :],
            mask=m[:, None],
            other=0.0,
        ).to(tl.float32)
        w02, w13 = tl.split(tl.reshape(wt, (BLOCK_C, 2, 2)))
        w0, w2 = tl.split(w02)
        w1, w3 = tl.split(w13)

        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()

        slot = tl.load(cache_indices_ptr + seq).to(tl.int64)
        if slot >= 0:
            cs_base = conv_state_ptr + slot * stride_cs_seq + c * stride_cs_dim
            s0 = tl.load(cs_base + 0 * stride_cs_tok, mask=m, other=0.0)
            s1 = tl.load(cs_base + 1 * stride_cs_tok, mask=m, other=0.0)
            s2 = tl.load(cs_base + 2 * stride_cs_tok, mask=m, other=0.0)

            if HAS_INTER:
                inter_slot = tl.load(inter_indices_ptr + seq).to(tl.int64)
                inter_base = (
                    inter_ptr + inter_slot * stride_inter_seq + c * stride_inter_dim
                )
                if DEDUP_INTER:
                    tl.store(inter_base + 0 * stride_inter_win, s1, mask=m)
                    tl.store(inter_base + 1 * stride_inter_win, s2, mask=m)

            for t in tl.static_range(SEQLEN):
                tok = tok_base + t
                xv = tl.load(
                    proj_ptr + tok * stride_proj_tok + VALUE_DIM + c,
                    mask=m,
                    other=0.0,
                )
                acc = s0.to(tl.float32) * w0
                acc += s1.to(tl.float32) * w1
                acc += s2.to(tl.float32) * w2
                acc += xv.to(tl.float32) * w3
                y = (acc * tl.sigmoid(acc)).to(proj_ptr.dtype.element_ty)

                _store_gdp_conv_split(
                    y,
                    c,
                    m,
                    tok,
                    q_out_ptr,
                    k_out_ptr,
                    v_out_ptr,
                    V_ALL,
                    K_ALL,
                    Q_DIM,
                    NUM_HEADS,
                    NUM_HOUSEHOLDER,
                    HEAD_K_DIM,
                    HEAD_V_DIM,
                    IS_HEAD_MAJOR,
                )

                s0 = s1
                s1 = s2
                s2 = xv.to(s0.dtype)
                if HAS_INTER:
                    if DEDUP_INTER:
                        tl.store(inter_base + (2 + t) * stride_inter_win, s2, mask=m)
                    else:
                        step_base = inter_base + t * stride_inter_step
                        tl.store(step_base + 0 * stride_inter_win, s0, mask=m)
                        tl.store(step_base + 1 * stride_inter_win, s1, mask=m)
                        tl.store(step_base + 2 * stride_inter_win, s2, mask=m)

            tl.store(cs_base + 0 * stride_cs_tok, s0, mask=m)
            tl.store(cs_base + 1 * stride_cs_tok, s1, mask=m)
            tl.store(cs_base + 2 * stride_cs_tok, s2, mask=m)
        else:
            zeros = tl.zeros((BLOCK_C,), dtype=proj_ptr.dtype.element_ty)
            for t in tl.static_range(SEQLEN):
                _store_gdp_conv_split(
                    zeros,
                    c,
                    m,
                    tok_base + t,
                    q_out_ptr,
                    k_out_ptr,
                    v_out_ptr,
                    V_ALL,
                    K_ALL,
                    Q_DIM,
                    NUM_HEADS,
                    NUM_HOUSEHOLDER,
                    HEAD_K_DIM,
                    HEAD_V_DIM,
                    IS_HEAD_MAJOR,
                )
        return

    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    if block < NUM_CONV_BLOCKS + NUM_Z_BLOCKS:
        z_blk = block - NUM_CONV_BLOCKS
        zc = z_blk * BLOCK_C + tl.arange(0, BLOCK_C)
        zm = zc < VALUE_DIM
        for t in tl.static_range(SEQLEN):
            tok = tok_base + t
            zv = tl.load(proj_ptr + tok * stride_proj_tok + zc, mask=zm, other=0.0)
            tl.store(z_out_ptr + tok * VALUE_DIM + zc, zv, mask=zm)
        return

    # Final block: extract contiguous b (with optional head-major transpose) + clamped a.
    B_DIM: tl.constexpr = NUM_HOUSEHOLDER * NUM_HEADS
    ab_offs = tl.arange(0, BLOCK_AB)
    b_mask = ab_offs < B_DIM
    a_mask = ab_offs < NUM_HEADS
    b_proj_off: tl.constexpr = VALUE_DIM + CONV_DIM
    a_proj_off: tl.constexpr = b_proj_off + B_DIM

    if HAS_A_UPPER:
        a_upper = tl.load(a_upper_ptr + ab_offs, mask=a_mask, other=0.0).to(tl.float32)

    if IS_HEAD_MAJOR:
        b_dst_off = (ab_offs % NUM_HOUSEHOLDER) * NUM_HEADS + (
            ab_offs // NUM_HOUSEHOLDER
        )
    else:
        b_dst_off = ab_offs

    for t in tl.static_range(SEQLEN):
        tok = tok_base + t
        row_ptr = proj_ptr + tok * stride_proj_tok
        bv = tl.load(row_ptr + b_proj_off + ab_offs, mask=b_mask, other=0.0)
        tl.store(b_out_ptr + tok * B_DIM + b_dst_off, bv, mask=b_mask)

        av = tl.load(row_ptr + a_proj_off + ab_offs, mask=a_mask, other=0.0)
        if HAS_A_UPPER:
            av = tl.minimum(av.to(tl.float32), a_upper).to(proj_ptr.dtype.element_ty)
        tl.store(a_out_ptr + tok * NUM_HEADS + ab_offs, av, mask=a_mask)


def fused_gdp_decode_prep(
    projected: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    cache_indices: torch.Tensor,
    *,
    num_heads: int,
    head_k_dim: int = 128,
    head_v_dim: int = 64,
    num_householder: int = 3,
    a_upper: Optional[torch.Tensor] = None,
    seqlen: int = 1,
    intermediate_conv_window: Optional[torch.Tensor] = None,
    intermediate_state_indices: Optional[torch.Tensor] = None,
    is_head_major: bool = False,
) -> GdpDecodePrepOutput:
    """Fused GDP decode/verify prep with PDL directly from `in_proj` output.

    Replaces separate `_clamp_decay_input`, `mixed_vkq.contiguous()`,
    `causal_conv1d_update`, `z.contiguous()`, and Q/K/V split with one PDL
    Triton kernel.

    Args:
        projected: ``(batch * seqlen, value_dim + conv_dim + n*H + H)`` from
            ``Mistral5GDPMixer.in_proj``, packed ``[z | V | K | Q | b | a]``.
        conv_state: ``(num_cache_lines, conv_dim, state_len)`` with
            ``state_len >= 3`` (updated in place for ``cache_indices >= 0``).
        conv_weight: ``(conv_dim, 4)`` contiguous depthwise conv weights.
        cache_indices: ``(batch,)`` int32/int64 pool slot indices (``< 0``
            padding rows skipped safely).
        a_upper: optional ``(num_heads,)`` FP32 cached decay upper bound
            (``Mistral5GDPMixer._a_upper`` for Flash).
        seqlen: tokens per request (``1`` for decode, ``draft_token_num`` for
            MTP target verify).
        intermediate_conv_window: optional 4D verify scratch buffer matching
            ``layer_cache.intermediate_conv_window[0]``.
        intermediate_state_indices: required when ``intermediate_conv_window``
            is provided; ``(batch,)`` scratch row indices.
        is_head_major: if ``True``, transposes ``[H, n, d] -> [n, H, d]`` on
            store (default ``False`` matches SGLang's Householder-major load).
    """
    value_dim = num_heads * head_v_dim
    v_all = num_householder * value_dim
    q_dim = num_heads * head_k_dim
    k_all = num_householder * q_dim
    conv_dim = v_all + k_all + q_dim
    b_dim = num_householder * num_heads
    expected_proj_dim = value_dim + conv_dim + b_dim + num_heads

    if projected.ndim != 2 or projected.stride(1) != 1:
        raise ValueError(
            f"Expected 2D last-dim contiguous projected, got shape={tuple(projected.shape)}, "
            f"stride={projected.stride()}."
        )
    if projected.shape[1] != expected_proj_dim:
        raise ValueError(
            f"projected width ({projected.shape[1]}) != expected ({expected_proj_dim})."
        )
    if seqlen <= 0 or projected.shape[0] % seqlen != 0:
        raise ValueError(
            f"projected rows ({projected.shape[0]}) must be divisible by seqlen ({seqlen})."
        )
    num_tokens = projected.shape[0]
    batch = num_tokens // seqlen

    if conv_weight.shape != (conv_dim, 4) or not conv_weight.is_contiguous():
        raise ValueError(
            f"Expected contiguous conv_weight ({conv_dim}, 4), got "
            f"shape={tuple(conv_weight.shape)}."
        )
    if (
        conv_state.ndim != 3
        or conv_state.shape[1] != conv_dim
        or conv_state.shape[2] < 3
    ):
        raise ValueError(
            f"Expected conv_state (N, {conv_dim}, >=3), got shape={tuple(conv_state.shape)}."
        )
    if (
        cache_indices.ndim != 1
        or cache_indices.shape[0] < batch
        or not cache_indices.is_contiguous()
    ):
        raise ValueError(
            f"Expected contiguous 1D cache_indices of len >= {batch}, got "
            f"shape={tuple(cache_indices.shape)}."
        )
    if a_upper is not None and (
        a_upper.shape != (num_heads,) or not a_upper.is_contiguous()
    ):
        raise ValueError(
            f"Expected contiguous a_upper ({num_heads},), got {tuple(a_upper.shape)}."
        )
    has_inter = intermediate_conv_window is not None
    if has_inter:
        if intermediate_state_indices is None:
            raise ValueError(
                "intermediate_state_indices is required with intermediate_conv_window."
            )
        if intermediate_conv_window.ndim != 4:
            raise ValueError(
                f"Expected 4D intermediate_conv_window, got shape={tuple(intermediate_conv_window.shape)}."
            )
        if (
            intermediate_state_indices.ndim != 1
            or intermediate_state_indices.shape[0] < batch
            or not intermediate_state_indices.is_contiguous()
        ):
            raise ValueError(
                f"Expected contiguous 1D intermediate_state_indices of len >= {batch}, "
                f"got shape={tuple(intermediate_state_indices.shape)}."
            )
        s_i_seq = intermediate_conv_window.stride(0)
        s_i_step = intermediate_conv_window.stride(1)
        s_i_dim = intermediate_conv_window.stride(2)
        s_i_win = intermediate_conv_window.stride(3)
        dedup_inter = s_i_step == s_i_win
    else:
        s_i_seq = s_i_step = s_i_dim = s_i_win = 0
        dedup_inter = False

    dtype = projected.dtype
    device = projected.device
    q_out = torch.empty((num_tokens, num_heads, head_k_dim), dtype=dtype, device=device)
    k_out = torch.empty(
        (num_tokens, num_householder, num_heads, head_k_dim), dtype=dtype, device=device
    )
    v_out = torch.empty(
        (num_tokens, num_householder, num_heads, head_v_dim), dtype=dtype, device=device
    )
    z_out = torch.empty((num_tokens, value_dim), dtype=dtype, device=device)
    a_out = torch.empty((num_tokens, num_heads), dtype=dtype, device=device)
    b_out = torch.empty((num_tokens, b_dim), dtype=dtype, device=device)

    if batch == 0:
        return GdpDecodePrepOutput(q_out, k_out, v_out, z_out, a_out, b_out)

    block_c = 512
    num_conv_blocks = triton.cdiv(conv_dim, block_c)
    num_z_blocks = triton.cdiv(value_dim, block_c)
    block_ab = max(16, triton.next_power_of_2(max(b_dim, num_heads)))
    use_pdl, launch_kwargs = _pdl_kwargs()

    _fused_gdp_decode_prep_kernel[(batch, num_conv_blocks + num_z_blocks + 1)](
        projected,
        projected.stride(0),
        conv_state,
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        conv_weight,
        cache_indices,
        conv_state if not has_inter else intermediate_conv_window,
        s_i_seq,
        s_i_step,
        s_i_dim,
        s_i_win,
        cache_indices if not has_inter else intermediate_state_indices,
        projected if a_upper is None else a_upper,
        q_out,
        k_out,
        v_out,
        z_out,
        a_out,
        b_out,
        VALUE_DIM=value_dim,
        CONV_DIM=conv_dim,
        V_ALL=v_all,
        K_ALL=k_all,
        Q_DIM=q_dim,
        NUM_HEADS=num_heads,
        NUM_HOUSEHOLDER=num_householder,
        HEAD_K_DIM=head_k_dim,
        HEAD_V_DIM=head_v_dim,
        SEQLEN=seqlen,
        BLOCK_C=block_c,
        NUM_CONV_BLOCKS=num_conv_blocks,
        NUM_Z_BLOCKS=num_z_blocks,
        BLOCK_AB=block_ab,
        HAS_A_UPPER=a_upper is not None,
        HAS_INTER=has_inter,
        DEDUP_INTER=dedup_inter,
        IS_HEAD_MAJOR=is_head_major,
        USE_PDL=use_pdl,
        num_warps=4,
        **launch_kwargs,
    )
    return GdpDecodePrepOutput(q_out, k_out, v_out, z_out, a_out, b_out)


@triton.jit
def _fused_gdp_prefill_pack_kernel(
    mixed_ptr,
    stride_mixed_tok,
    a_ptr,
    stride_a_tok,
    b_ptr,
    stride_b_tok,
    a_log_ptr,
    dt_bias_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    g_out_ptr,
    b_out_ptr,
    num_tokens,
    lower_bound,
    CONV_DIM: tl.constexpr,
    V_ALL: tl.constexpr,
    K_ALL: tl.constexpr,
    Q_DIM: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NUM_CONV_BLOCKS: tl.constexpr,
    BLOCK_AB: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_LOWER_BOUND: tl.constexpr,
    LOG_DECAY: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    tok_base = tl.program_id(0).to(tl.int64) * BLOCK_T
    block = tl.program_id(1)

    if block < NUM_CONV_BLOCKS:
        c = block * BLOCK_C + tl.arange(0, BLOCK_C)
        m = c < CONV_DIM
        is_v = c < V_ALL
        is_k = (c >= V_ALL) & (c < V_ALL + K_ALL)
        is_q = c >= V_ALL + K_ALL
        vc = tl.where(is_v, c, 0)
        kc = tl.where(is_k, c - V_ALL, 0)
        qc = tl.where(is_q, c - V_ALL - K_ALL, 0)

        for dt in tl.static_range(BLOCK_T):
            tok = tok_base + dt
            if tok < num_tokens:
                val = tl.load(mixed_ptr + tok * stride_mixed_tok + c, mask=m, other=0.0)
                tl.store(v_out_ptr + tok * V_ALL + vc, val, mask=m & is_v)
                tl.store(k_out_ptr + tok * K_ALL + kc, val, mask=m & is_k)
                tl.store(q_out_ptr + tok * Q_DIM + qc, val, mask=m & is_q)
        return

    B_DIM: tl.constexpr = NUM_HOUSEHOLDER * NUM_HEADS
    offs = tl.arange(0, BLOCK_AB)
    a_mask = offs < NUM_HEADS
    b_mask = offs < B_DIM
    neg_exp_a_log = -tl.exp(
        tl.load(a_log_ptr + offs, mask=a_mask, other=0.0).to(tl.float32)
    )
    dt_bias = tl.load(dt_bias_ptr + offs, mask=a_mask, other=0.0).to(tl.float32)

    for dt in tl.static_range(BLOCK_T):
        tok = tok_base + dt
        if tok < num_tokens:
            av = tl.load(a_ptr + tok * stride_a_tok + offs, mask=a_mask, other=0.0).to(
                tl.float32
            )
            x = av + dt_bias
            # Match torch.nn.functional.softplus (beta=1, threshold=20).
            softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
            g = neg_exp_a_log * softplus
            if HAS_LOWER_BOUND:
                g = tl.maximum(g, lower_bound)
            if not LOG_DECAY:
                g = tl.exp(g)
            tl.store(g_out_ptr + tok * NUM_HEADS + offs, g, mask=a_mask)

            bv = tl.load(b_ptr + tok * stride_b_tok + offs, mask=b_mask, other=0.0).to(
                tl.float32
            )
            tl.store(b_out_ptr + tok * B_DIM + offs, tl.sigmoid(bv), mask=b_mask)


def fused_gdp_prefill_pack(
    mixed: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    g_out: torch.Tensor,
    b_out: torch.Tensor,
    *,
    num_heads: int,
    head_k_dim: int = 128,
    head_v_dim: int = 64,
    num_householder: int = 3,
    lower_bound: Optional[float] = None,
    log_decay: bool = True,
) -> None:
    """Fused GDP prefill Q/K/V unpack + FP32 decay/beta gates directly into bucket buffers.

    Replaces ``gdp_split_conv_output``, ``_clamp_decay_input``, ``gdp_gates``,
    and 5 separate bucket-pad ``.copy_()`` calls with a single PDL Triton kernel.
    Writes only rows ``0..num_tokens-1`` into pre-allocated contiguous outputs
    (which may have larger padded length ``t_pad >= num_tokens``).
    """
    num_tokens = mixed.shape[0]
    v_all = num_householder * num_heads * head_v_dim
    q_dim = num_heads * head_k_dim
    k_all = num_householder * q_dim
    conv_dim = v_all + k_all + q_dim
    b_dim = num_householder * num_heads

    if mixed.ndim != 2 or mixed.shape[1] != conv_dim or mixed.stride(1) != 1:
        raise ValueError(
            f"Expected 2D last-dim contiguous mixed (T, {conv_dim}), got "
            f"shape={tuple(mixed.shape)}, stride={mixed.stride()}."
        )
    if a.shape != (num_tokens, num_heads) or a.stride(1) != 1:
        raise ValueError(
            f"Expected last-dim contiguous a ({num_tokens}, {num_heads}), got "
            f"shape={tuple(a.shape)}, stride={a.stride()}."
        )
    if b.shape != (num_tokens, b_dim) or b.stride(1) != 1:
        raise ValueError(
            f"Expected last-dim contiguous b ({num_tokens}, {b_dim}), got "
            f"shape={tuple(b.shape)}, stride={b.stride()}."
        )
    if A_log.shape != (num_heads,) or dt_bias.shape != (num_heads,):
        raise ValueError(
            f"Expected A_log/dt_bias shape ({num_heads},), got "
            f"{tuple(A_log.shape)} / {tuple(dt_bias.shape)}."
        )
    if num_tokens == 0:
        return

    block_c = 1024
    num_conv_blocks = triton.cdiv(conv_dim, block_c)
    block_ab = max(16, triton.next_power_of_2(max(b_dim, num_heads)))
    block_t = 1 if num_tokens <= 512 else 4
    use_pdl, launch_kwargs = _pdl_kwargs()

    _fused_gdp_prefill_pack_kernel[
        (triton.cdiv(num_tokens, block_t), num_conv_blocks + 1)
    ](
        mixed,
        mixed.stride(0),
        a,
        a.stride(0),
        b,
        b.stride(0),
        A_log,
        dt_bias,
        q_out,
        k_out,
        v_out,
        g_out,
        b_out,
        num_tokens,
        0.0 if lower_bound is None else float(lower_bound),
        CONV_DIM=conv_dim,
        V_ALL=v_all,
        K_ALL=k_all,
        Q_DIM=q_dim,
        NUM_HEADS=num_heads,
        NUM_HOUSEHOLDER=num_householder,
        BLOCK_C=block_c,
        NUM_CONV_BLOCKS=num_conv_blocks,
        BLOCK_AB=block_ab,
        BLOCK_T=block_t,
        HAS_LOWER_BOUND=lower_bound is not None,
        LOG_DECAY=log_decay,
        USE_PDL=use_pdl,
        num_warps=4,
        **launch_kwargs,
    )
