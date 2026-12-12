# Copyright 2023-2024 SGLang Team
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
# ==============================================================================
"""Fused Triton kernel for DFlash KV materialization.

Combines: KV projection + RMSNorm + RoPE, then pool-managed KV writes.
"""

from typing import Callable, List, Optional, Tuple

import msgspec
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import (
    rowmajor_gemm,
    rowmajor_gemm_applies,
)
from sglang.srt.utils import is_hip

_is_hip = is_hip()


class FusedKVCache(msgspec.Struct, frozen=True, kw_only=True):
    """Every draft layer's K and V cache, in layer order, as int64 device addresses."""

    k_ptrs: torch.Tensor
    v_ptrs: torch.Tensor
    # Elements from one slot (page_size 1) or HND page to the next.
    row_stride: int
    page_size: int


def _is_capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


@triton.jit
def _norm_rope_k(
    k_base,
    k_norm_weight_row,
    eps,
    cos_sin_base,
    offs,
    mask_hd,
    mask_half,
    head_dim: tl.constexpr,
    half_rotary_dim: tl.constexpr,
):
    """FP32 (normed K, first rotated half, second rotated half) of one K head."""
    k_raw = tl.load(k_base + offs, mask=mask_hd, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(k_raw * k_raw) / head_dim + eps)
    norm_w = tl.load(k_norm_weight_row + offs, mask=mask_hd, other=1.0).to(tl.float32)
    k_normed = k_raw * inv_rms * norm_w

    cos_v = tl.load(cos_sin_base + offs, mask=mask_half, other=1.0).to(tl.float32)
    sin_v = tl.load(
        cos_sin_base + half_rotary_dim + offs, mask=mask_half, other=0.0
    ).to(tl.float32)

    k_first = tl.where(mask_half, k_normed, 0.0)
    k_second_raw = tl.load(
        k_base + half_rotary_dim + offs, mask=mask_half, other=0.0
    ).to(tl.float32)
    norm_w_second = tl.load(
        k_norm_weight_row + half_rotary_dim + offs, mask=mask_half, other=1.0
    ).to(tl.float32)
    k_second = k_second_raw * inv_rms * norm_w_second

    k_rot_first = k_first * cos_v - k_second * sin_v
    k_rot_second = k_second * cos_v + k_first * sin_v
    return k_normed, k_rot_first, k_rot_second


@triton.jit
def _store_kv_head(
    k_write,
    v_write,
    v_raw,
    k_normed,
    k_rot_first,
    k_rot_second,
    offs,
    mask_hd,
    mask_half,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    half_rotary_dim: tl.constexpr,
):
    tl.store(v_write + offs, v_raw, mask=mask_hd)
    tl.store(k_write + offs, k_rot_first.to(v_raw.dtype), mask=mask_half)
    tl.store(
        k_write + half_rotary_dim + offs, k_rot_second.to(v_raw.dtype), mask=mask_half
    )
    mask_pass = (offs >= rotary_dim) & (offs < head_dim)
    tl.store(k_write + offs, k_normed.to(v_raw.dtype), mask=mask_pass)


@triton.jit
def _fused_norm_rope_kernel_stacked(
    kv_ptr,  # [total_ctx, n_layers, kv_size * 2]
    k_norm_weight_ptr,  # [n_layers, head_dim]
    eps_ptr,  # [n_layers]
    cos_sin_cache_ptr,  # [max_pos, rotary_dim]
    positions_ptr,  # [total_ctx]
    k_out_ptr,  # [n_layers, total_ctx, num_kv_heads, head_dim]
    v_out_ptr,  # [n_layers, total_ctx, num_kv_heads, head_dim]
    kv_stride_ctx,
    kv_stride_layer,
    k_norm_weight_stride_layer,
    cos_sin_stride_pos,
    k_out_stride_layer,
    k_out_stride_ctx,
    k_out_stride_head,
    v_out_stride_layer,
    v_out_stride_ctx,
    v_out_stride_head,
    total_ctx,
    n_layers: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    kv_size: tl.constexpr,
    rotary_dim: tl.constexpr,
    half_rotary_dim: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    """Fused RMSNorm(K) + RoPE(K) materialization. Grid: (total_ctx, num_kv_heads, n_layers)."""
    ctx_id = tl.program_id(0)
    head_id = tl.program_id(1)
    layer_id = tl.program_id(2)
    if ctx_id >= total_ctx or layer_id >= n_layers:
        return

    position = tl.load(positions_ptr + ctx_id)
    eps = tl.load(eps_ptr + layer_id).to(tl.float32)
    kv_base = kv_ptr + ctx_id * kv_stride_ctx + layer_id * kv_stride_layer
    k_base = kv_base + head_id * head_dim
    v_base = kv_base + kv_size + head_id * head_dim
    k_write = (
        k_out_ptr
        + layer_id * k_out_stride_layer
        + ctx_id * k_out_stride_ctx
        + head_id * k_out_stride_head
    )
    v_write = (
        v_out_ptr
        + layer_id * v_out_stride_layer
        + ctx_id * v_out_stride_ctx
        + head_id * v_out_stride_head
    )

    offs = tl.arange(0, BLOCK_HD)
    mask_hd = offs < head_dim
    mask_half = offs < half_rotary_dim

    v_raw = tl.load(v_base + offs, mask=mask_hd, other=0.0)
    k_normed, k_rot_first, k_rot_second = _norm_rope_k(
        k_base,
        k_norm_weight_ptr + layer_id * k_norm_weight_stride_layer,
        eps,
        cos_sin_cache_ptr + position * cos_sin_stride_pos,
        offs,
        mask_hd,
        mask_half,
        head_dim,
        half_rotary_dim,
    )

    _store_kv_head(
        k_write,
        v_write,
        v_raw,
        k_normed,
        k_rot_first,
        k_rot_second,
        offs,
        mask_hd,
        mask_half,
        head_dim,
        rotary_dim,
        half_rotary_dim,
    )


@triton.jit
def _fused_norm_rope_store_stacked_kernel(
    kv_ptr,  # [total_ctx, n_layers, kv_size * 2]
    k_norm_weight_ptr,  # [n_layers, head_dim]
    eps_ptr,  # [n_layers]
    cos_sin_cache_ptr,  # [max_pos, rotary_dim]
    positions_ptr,  # [total_ctx]
    k_cache_ptrs,  # [n_layers] int64 addresses of the layers' K caches
    v_cache_ptrs,  # [n_layers] int64 addresses of the layers' V caches
    loc_ptr,  # [total_ctx] slot ids
    commit_len_ptr,  # [total_ctx // rows_per_req] int32, read only with HAS_COMMIT
    kv_stride_ctx,
    kv_stride_layer,
    k_norm_weight_stride_layer,
    cos_sin_stride_pos,
    cache_row_stride,
    rows_per_req,
    total_ctx,
    n_layers: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    kv_size: tl.constexpr,
    rotary_dim: tl.constexpr,
    half_rotary_dim: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    PAGE: tl.constexpr,
    HAS_COMMIT: tl.constexpr,
):
    """_fused_norm_rope_kernel_stacked storing into each layer's cache at its slot,
    HND ([pages, heads, PAGE, head_dim]) when PAGE > 1; with HAS_COMMIT only each
    request's first commit_len rows. Grid: (total_ctx, num_kv_heads, n_layers)."""
    ctx_id = tl.program_id(0)
    head_id = tl.program_id(1)
    layer_id = tl.program_id(2)
    if ctx_id >= total_ctx or layer_id >= n_layers:
        return
    if HAS_COMMIT:
        commit_len = tl.load(commit_len_ptr + ctx_id // rows_per_req)
        if ctx_id % rows_per_req >= commit_len:
            return

    loc = tl.load(loc_ptr + ctx_id).to(tl.int64)
    position = tl.load(positions_ptr + ctx_id)
    eps = tl.load(eps_ptr + layer_id).to(tl.float32)
    kv_base = kv_ptr + ctx_id * kv_stride_ctx + layer_id * kv_stride_layer
    k_base = kv_base + head_id * head_dim
    v_base = kv_base + kv_size + head_id * head_dim
    cache_off = (
        (loc // PAGE) * cache_row_stride
        + head_id * (PAGE * head_dim)
        + (loc % PAGE) * head_dim
    )
    cache_ty = tl.pointer_type(kv_ptr.dtype.element_ty)
    k_write = tl.load(k_cache_ptrs + layer_id).to(cache_ty) + cache_off
    v_write = tl.load(v_cache_ptrs + layer_id).to(cache_ty) + cache_off

    offs = tl.arange(0, BLOCK_HD)
    mask_hd = offs < head_dim
    mask_half = offs < half_rotary_dim

    v_raw = tl.load(v_base + offs, mask=mask_hd, other=0.0)
    k_normed, k_rot_first, k_rot_second = _norm_rope_k(
        k_base,
        k_norm_weight_ptr + layer_id * k_norm_weight_stride_layer,
        eps,
        cos_sin_cache_ptr + position * cos_sin_stride_pos,
        offs,
        mask_hd,
        mask_half,
        head_dim,
        half_rotary_dim,
    )
    _store_kv_head(
        k_write,
        v_write,
        v_raw,
        k_normed,
        k_rot_first,
        k_rot_second,
        offs,
        mask_hd,
        mask_half,
        head_dim,
        rotary_dim,
        half_rotary_dim,
    )


def _fused_norm_rope_stacked(
    kv: torch.Tensor,  # [total_ctx, n_layers, kv_size*2]
    k_norm_weight: torch.Tensor,  # [n_layers, head_dim]
    eps: torch.Tensor,  # [n_layers]
    cos_sin_cache: torch.Tensor,  # [max_pos, rotary_dim]
    positions: torch.Tensor,  # [total_ctx]
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    k_out: Optional[torch.Tensor] = None,
    v_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused RMSNorm + RoPE materialization for all layers."""
    if kv.ndim != 3:
        raise ValueError(
            "Invalid stacked fused KV projection shape: "
            f"got {tuple(kv.shape)}, expected 3D [total_ctx, n_layers, kv_size*2]."
        )

    total_ctx, n_layers, kv_dim = kv.shape
    if total_ctx == 0:
        empty = torch.empty(
            (n_layers, 0, num_kv_heads, head_dim), dtype=kv.dtype, device=kv.device
        )
        return empty, empty

    kv_size = num_kv_heads * head_dim
    if kv_dim != kv_size * 2:
        raise ValueError(
            "Invalid fused KV projection shape: "
            f"got {tuple(kv.shape)}, expected trailing dim {kv_size * 2}."
        )
    if rotary_dim <= 0 or rotary_dim > head_dim or rotary_dim % 2 != 0:
        raise ValueError(
            "Invalid fused KV rotary/head dim pair: "
            f"rotary_dim={rotary_dim}, head_dim={head_dim}."
        )
    if k_norm_weight.shape != (n_layers, head_dim):
        raise ValueError(
            "Invalid stacked k_norm_weight shape for fused KV materialization: "
            f"got {tuple(k_norm_weight.shape)}, expected {(n_layers, head_dim)}."
        )
    if eps.shape != (n_layers,):
        raise ValueError(
            "Invalid stacked eps shape for fused KV materialization: "
            f"got {tuple(eps.shape)}, expected {(n_layers,)}."
        )

    half_rotary_dim = rotary_dim // 2
    BLOCK_HD = triton.next_power_of_2(head_dim)

    if positions.device != kv.device:
        positions = positions.to(device=kv.device, dtype=torch.int64)
    elif positions.dtype != torch.int64:
        positions = positions.to(torch.int64)

    expected_shape = (n_layers, total_ctx, num_kv_heads, head_dim)
    if k_out is None:
        k_out = torch.empty(expected_shape, dtype=kv.dtype, device=kv.device)
    else:
        if k_out.shape != expected_shape:
            raise ValueError(
                "Invalid k_out shape for fused KV materialization: "
                f"got {tuple(k_out.shape)}, expected {expected_shape}."
            )
        if k_out.device != kv.device or k_out.dtype != kv.dtype:
            raise ValueError(
                "Invalid k_out device/dtype for fused KV materialization: "
                f"got device={k_out.device}, dtype={k_out.dtype}, "
                f"expected device={kv.device}, dtype={kv.dtype}."
            )
    if v_out is None:
        v_out = torch.empty_like(k_out)
    else:
        if v_out.shape != expected_shape:
            raise ValueError(
                "Invalid v_out shape for fused KV materialization: "
                f"got {tuple(v_out.shape)}, expected {expected_shape}."
            )
        if v_out.device != kv.device or v_out.dtype != kv.dtype:
            raise ValueError(
                "Invalid v_out device/dtype for fused KV materialization: "
                f"got device={v_out.device}, dtype={v_out.dtype}, "
                f"expected device={kv.device}, dtype={kv.dtype}."
            )

    _fused_norm_rope_kernel_stacked[(total_ctx, num_kv_heads, n_layers)](
        kv,
        k_norm_weight,
        eps,
        cos_sin_cache,
        positions,
        k_out,
        v_out,
        kv.stride(0),
        kv.stride(1),
        k_norm_weight.stride(0),
        cos_sin_cache.stride(0),
        k_out.stride(0),
        k_out.stride(1),
        k_out.stride(2),
        v_out.stride(0),
        v_out.stride(1),
        v_out.stride(2),
        total_ctx,
        n_layers,
        num_kv_heads,
        head_dim,
        kv_size,
        rotary_dim,
        half_rotary_dim,
        BLOCK_HD,
    )
    return k_out, v_out


class FusedKVMaterializeHelper:
    """Fused KV materialization helper using batched projection.

    Uses a single large GEMM across all layers, then a Triton kernel for fused
    RMSNorm + RoPE materialization across all layers.
    """

    def __init__(
        self,
        layers: List,
        rotary_emb,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
        max_position_hint: Optional[int] = None,
    ):
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rotary_emb = rotary_emb
        self.n_layers = len(layers)
        self.device = device
        self.kv_size = self.num_kv_heads * self.head_dim
        self.layer_out_dim = 2 * self.kv_size

        self.rotary_dim = int(getattr(rotary_emb, "rotary_dim", head_dim))
        self.is_neox_style = bool(getattr(rotary_emb, "is_neox_style", True))

        if not self.is_neox_style:
            raise NotImplementedError("Only neox-style RoPE is supported.")
        if not 0 < self.rotary_dim <= self.head_dim or self.rotary_dim % 2 != 0:
            raise ValueError(
                "Invalid fused KV rotary/head dim pair: "
                f"rotary_dim={self.rotary_dim}, head_dim={self.head_dim}."
            )

        self.max_position_hint = (
            max(int(max_position_hint) - 1, 0)
            if max_position_hint is not None
            else None
        )
        self._reserved_rope_cache_len = int(
            getattr(self.rotary_emb, "cos_sin_cache", torch.empty((0,))).shape[0]
        )
        self._mm_out_supported = True
        self._workspace_capacity = 0
        self._workspace_dtype: Optional[torch.dtype] = None
        self._proj_workspace: Optional[torch.Tensor] = None
        self._k_workspace: Optional[torch.Tensor] = None
        self._v_workspace: Optional[torch.Tensor] = None

        kv_weights = []
        k_norm_weights = []
        eps_values = []

        for layer_id, layer in enumerate(layers):
            attn = layer.self_attn
            if int(attn.num_kv_heads) != self.num_kv_heads:
                raise ValueError(
                    "num_kv_heads mismatch across layers for fused KV path: "
                    f"expected {self.num_kv_heads}, got {int(attn.num_kv_heads)} at layer {layer_id}."
                )
            if int(attn.head_dim) != self.head_dim:
                raise ValueError(
                    "head_dim mismatch across layers for fused KV path: "
                    f"expected {self.head_dim}, got {int(attn.head_dim)} at layer {layer_id}."
                )
            layer_rotary_dim = int(
                getattr(attn.rotary_emb, "rotary_dim", self.head_dim)
            )
            layer_is_neox = bool(getattr(attn.rotary_emb, "is_neox_style", True))
            if (
                layer_rotary_dim != self.rotary_dim
                or layer_is_neox != self.is_neox_style
            ):
                raise ValueError(
                    "RoPE config mismatch across layers for fused KV path: "
                    f"expected (rotary_dim={self.rotary_dim}, neox={self.is_neox_style}), "
                    f"got (rotary_dim={layer_rotary_dim}, neox={layer_is_neox}) at layer {layer_id}."
                )

            qkv_w = attn.qkv_proj.weight
            kv_weight = qkv_w[attn.q_size : attn.q_size + 2 * attn.kv_size]
            kv_weights.append(kv_weight)
            k_norm_weights.append(attn.k_norm.weight)
            eps_values.append(float(attn.k_norm.variance_epsilon))

        # Row-major [n_layers * 2 * kv_size, hidden]: hipBLASLt on a transposed copy picks a
        # far slower kernel (gfx1250, Muse Spark TP8 [1280, 8192] at 8 rows).
        self.flat_kv_weight = torch.stack(kv_weights).reshape(
            self.n_layers * self.layer_out_dim, -1
        )
        self.k_norm_weights = torch.stack(k_norm_weights).contiguous()
        self.eps_values = torch.tensor(
            eps_values, dtype=torch.float32, device=self.device
        )

        if self.max_position_hint is not None:
            self._ensure_rope_cache(self.max_position_hint)

    def _ensure_rope_cache(self, max_position: int) -> torch.Tensor:
        if max_position + 1 > self._reserved_rope_cache_len:
            ensure_cos_sin_cache_length = getattr(
                self.rotary_emb, "_ensure_cos_sin_cache_length", None
            )
            if callable(ensure_cos_sin_cache_length):
                ensure_cos_sin_cache_length(max_position)
                self._reserved_rope_cache_len = int(
                    self.rotary_emb.cos_sin_cache.shape[0]
                )

        cos_sin_cache = self.rotary_emb.cos_sin_cache
        if max_position >= int(cos_sin_cache.shape[0]):
            raise RuntimeError(
                "RoPE cos/sin cache is too short for fused KV materialization: "
                f"max_position={max_position}, cache_len={int(cos_sin_cache.shape[0])}."
            )
        if cos_sin_cache.device != self.device:
            cos_sin_cache = cos_sin_cache.to(self.device)
        return cos_sin_cache

    def _ensure_workspace(self, total_ctx: int, dtype: torch.dtype) -> None:
        if (
            self._workspace_capacity >= total_ctx
            and self._workspace_dtype == dtype
            and self._proj_workspace is not None
            and self._k_workspace is not None
            and self._v_workspace is not None
        ):
            return

        new_capacity = max(1, total_ctx)
        if self._workspace_capacity > 0:
            new_capacity = max(new_capacity, self._workspace_capacity * 2)

        self._proj_workspace = torch.empty(
            (new_capacity, self.n_layers * self.layer_out_dim),
            dtype=dtype,
            device=self.device,
        )
        self._k_workspace = torch.empty(
            (self.n_layers, new_capacity, self.num_kv_heads, self.head_dim),
            dtype=dtype,
            device=self.device,
        )
        self._v_workspace = torch.empty_like(self._k_workspace)
        self._workspace_capacity = new_capacity
        self._workspace_dtype = dtype

    def _project(
        self, ctx_hidden: torch.Tensor, positions: torch.Tensor, *, capturing: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stacked K/V projection [total_ctx, n_layers, 2 * kv_size], device int64
        positions and the RoPE cos/sin table they index."""
        total_ctx = ctx_hidden.shape[0]
        if positions.ndim != 1:
            positions = positions.reshape(-1)
        if positions.numel() != total_ctx:
            raise ValueError(
                "positions must match ctx_hidden token count for fused KV materialization: "
                f"positions={positions.numel()}, total_ctx={total_ctx}."
            )

        if ctx_hidden.device != self.device:
            ctx_hidden = ctx_hidden.to(self.device, non_blocking=True)
        if ctx_hidden.dtype != self.flat_kv_weight.dtype:
            ctx_hidden = ctx_hidden.to(self.flat_kv_weight.dtype)
        if positions.device != self.device:
            positions = positions.to(
                device=self.device, dtype=torch.int64, non_blocking=True
            )
        elif positions.dtype != torch.int64:
            positions = positions.to(torch.int64)

        max_position = (
            self.max_position_hint
            if self.max_position_hint is not None
            else int(positions.max().item())
        )
        cos_sin_cache = self._ensure_rope_cache(max_position)

        # A captured graph keeps writing to the buffers it saw at capture, and a later,
        # larger eager call reallocates the workspace, so capture uses the graph's pool.
        if capturing:
            proj_out_2d = None
        else:
            self._ensure_workspace(total_ctx, ctx_hidden.dtype)
            assert self._proj_workspace is not None
            proj_out_2d = self._proj_workspace[:total_ctx]

        if _is_hip and rowmajor_gemm_applies(ctx_hidden, self.flat_kv_weight):
            proj_out_2d = rowmajor_gemm(ctx_hidden, self.flat_kv_weight)
        elif self._mm_out_supported and proj_out_2d is not None:
            try:
                torch.mm(ctx_hidden, self.flat_kv_weight.t(), out=proj_out_2d)
            except Exception:
                self._mm_out_supported = False
                proj_out_2d = torch.mm(ctx_hidden, self.flat_kv_weight.t())
        else:
            proj_out_2d = torch.mm(ctx_hidden, self.flat_kv_weight.t())

        proj_out = proj_out_2d.view(total_ctx, self.n_layers, self.layer_out_dim)
        return proj_out, positions, cos_sin_cache

    def materialize(
        self,
        ctx_hidden: torch.Tensor,
        positions: torch.Tensor,
        write_layer_kv: Callable[[int, torch.Tensor, torch.Tensor], None],
    ) -> None:
        """Materialize KV cache for all layers using batched projection."""
        total_ctx = ctx_hidden.shape[0]
        if total_ctx == 0:
            return

        capturing = _is_capturing()
        proj_out, positions, cos_sin_cache = self._project(
            ctx_hidden, positions, capturing=capturing
        )
        tmp_k = tmp_v = None
        if not capturing:
            assert self._k_workspace is not None
            assert self._v_workspace is not None
            tmp_k = self._k_workspace[:, :total_ctx]
            tmp_v = self._v_workspace[:, :total_ctx]
        cache_k, cache_v = _fused_norm_rope_stacked(
            proj_out,
            self.k_norm_weights,
            self.eps_values,
            cos_sin_cache,
            positions,
            self.num_kv_heads,
            self.head_dim,
            self.rotary_dim,
            k_out=tmp_k,
            v_out=tmp_v,
        )
        for layer_idx in range(self.n_layers):
            write_layer_kv(layer_idx, cache_k[layer_idx], cache_v[layer_idx])

    def cache_for(
        self,
        *,
        k_buffers: List[torch.Tensor],
        v_buffers: List[torch.Tensor],
        page_size: int,
    ) -> Optional[FusedKVCache]:
        """Every layer's K/V cache, in layer order, for materialize_into_cache; None
        unless they are same-shape contiguous buffers of the projection dtype with
        [rows, num_kv_heads, head_dim] (page_size 1) or HND pages."""
        if page_size == 1:
            slot_shape = (self.num_kv_heads, self.head_dim)
        else:
            slot_shape = (self.num_kv_heads, page_size, self.head_dim)
        buffers = list(k_buffers) + list(v_buffers)
        if len(k_buffers) != self.n_layers or len(v_buffers) != self.n_layers:
            return None
        if any(
            buf.dtype != self.flat_kv_weight.dtype
            or buf.device != self.flat_kv_weight.device
            or not buf.is_contiguous()
            or buf.shape != buffers[0].shape
            or tuple(buf.shape[1:]) != slot_shape
            for buf in buffers
        ):
            return None
        return FusedKVCache(
            k_ptrs=torch.tensor(
                [buf.data_ptr() for buf in k_buffers],
                dtype=torch.int64,
                device=self.device,
            ),
            v_ptrs=torch.tensor(
                [buf.data_ptr() for buf in v_buffers],
                dtype=torch.int64,
                device=self.device,
            ),
            row_stride=int(buffers[0].stride(0)),
            page_size=page_size,
        )

    def materialize_into_cache(
        self,
        *,
        ctx_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache: FusedKVCache,
        loc: torch.Tensor,
        commit_lens: Optional[torch.Tensor] = None,
    ) -> None:
        """materialize() with the K/V written straight into `cache` at `loc`: all
        rows, or with commit_lens ([bs]) only each request's first commit_lens rows
        of a [bs, rows_per_req] loc."""
        total_ctx = ctx_hidden.shape[0]
        if total_ctx == 0:
            return
        if loc.numel() != total_ctx:
            raise ValueError(
                f"loc must hold one slot per context row, got loc={tuple(loc.shape)} "
                f"for total_ctx={total_ctx}."
            )
        loc = loc.contiguous()
        has_commit = commit_lens is not None
        if has_commit:
            if loc.ndim != 2 or loc.shape[0] != commit_lens.numel():
                raise ValueError(
                    "commit_lens needs a [bs, rows_per_req] loc, got "
                    f"loc={tuple(loc.shape)}, commit_lens={tuple(commit_lens.shape)}."
                )
            rows_per_req = int(loc.shape[1])
            commit_lens = commit_lens.to(torch.int32).contiguous()
        else:
            rows_per_req = 1
            # Unread without HAS_COMMIT.
            commit_lens = loc
        proj_out, positions, cos_sin_cache = self._project(
            ctx_hidden, positions, capturing=_is_capturing()
        )
        _fused_norm_rope_store_stacked_kernel[
            (total_ctx, self.num_kv_heads, self.n_layers)
        ](
            proj_out,
            self.k_norm_weights,
            self.eps_values,
            cos_sin_cache,
            positions,
            cache.k_ptrs,
            cache.v_ptrs,
            loc,
            commit_lens,
            proj_out.stride(0),
            proj_out.stride(1),
            self.k_norm_weights.stride(0),
            cos_sin_cache.stride(0),
            cache.row_stride,
            rows_per_req,
            total_ctx,
            n_layers=self.n_layers,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            kv_size=self.kv_size,
            rotary_dim=self.rotary_dim,
            half_rotary_dim=self.rotary_dim // 2,
            BLOCK_HD=triton.next_power_of_2(self.head_dim),
            PAGE=cache.page_size,
            HAS_COMMIT=has_commit,
        )
