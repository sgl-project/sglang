# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch implementation of Dexmal DM1-Flash (DM05Qwen35ForCausalLM).

Implements the exact Qwen3.5 vision encoder, 32-layer hybrid GatedDeltaNet plus
full-attention VLM backbone with greedy CoT decoding, and 8-layer AdaRMSNorm
conditional Flow Matching action expert.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import msgspec
import torch
import torch.nn.functional as F
from torch import nn

from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    validate_dm1_flash_tp_dims,
)
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_decode import (
    fused_decode_layers,
    fused_lm_head,
)

try:
    import sgl_kernel as _sgl_kernel
except ImportError:
    _sgl_kernel = None

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _dm1_gqa_splitk_stage1(
        Q,
        K,
        V,
        SLOT,
        Mid_O,
        Mid_LSE,
        stride_qh,
        stride_kh,
        stride_ks,
        stride_vh,
        stride_vs,
        stride_moh,
        stride_mok,
        stride_mlh,
        sm_scale,
        GQA_GROUP: tl.constexpr,
        D_HEAD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        h = tl.program_id(0)
        split_id = tl.program_id(1)
        kv_h = h // GQA_GROUP
        max_pos = tl.load(SLOT) + 1
        chunk = (max_pos + NUM_SPLITS - 1) // NUM_SPLITS
        start_s = split_id * chunk
        end_s = tl.minimum(start_s + chunk, max_pos)
        offs_d = tl.arange(0, D_HEAD)
        if start_s >= end_s:
            tl.store(Mid_LSE + h * stride_mlh + split_id, -float("inf"))
            tl.store(
                Mid_O + h * stride_moh + split_id * stride_mok + offs_d,
                tl.zeros([D_HEAD], dtype=tl.float32),
            )
            return
        q = tl.load(Q + h * stride_qh + offs_d).to(tl.float32) * sm_scale
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([D_HEAD], dtype=tl.float32)
        for start_n in range(start_s, end_s, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < end_s
            k = tl.load(
                K + kv_h * stride_kh + offs_n[:, None] * stride_ks + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            qk = tl.sum(k * q[None, :], axis=1)
            qk = tl.where(mask_n, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=0))
            p = tl.exp(qk - m_ij)
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            v = tl.load(
                V + kv_h * stride_vh + offs_n[:, None] * stride_vs + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_ij
        tl.store(Mid_O + h * stride_moh + split_id * stride_mok + offs_d, acc / l_i)
        tl.store(Mid_LSE + h * stride_mlh + split_id, m_i + tl.log(l_i))

    @triton.jit
    def _dm1_gqa_splitk_stage2(
        Mid_O,
        Mid_LSE,
        Out,
        stride_moh,
        stride_mok,
        stride_mlh,
        stride_oh,
        D_HEAD: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        h = tl.program_id(0)
        offs_s = tl.arange(0, NUM_SPLITS)
        offs_d = tl.arange(0, D_HEAD)
        lse = tl.load(Mid_LSE + h * stride_mlh + offs_s)
        m = tl.max(lse, axis=0)
        w = tl.exp(lse - m)
        w = w / tl.sum(w, axis=0)
        mid = tl.load(
            Mid_O + h * stride_moh + offs_s[:, None] * stride_mok + offs_d[None, :]
        )
        out = tl.sum(mid * w[:, None], axis=0)
        tl.store(Out + h * stride_oh + offs_d, out.to(Out.dtype.element_ty))

except ImportError:
    _dm1_gqa_splitk_stage1 = None
    _dm1_gqa_splitk_stage2 = None

_STOP_TOKEN_ID = 248046
_MAX_CONTEXT = 4096


class DM1FlashArchConfig(msgspec.Struct, frozen=True):
    """Architecture dimensions parsed from a DM1-Flash config.json."""

    vision_depth: int = 24
    vision_hidden_size: int = 1024
    vision_intermediate_size: int = 4096
    vision_num_heads: int = 16
    vision_patch_size: int = 16
    vision_temporal_patch_size: int = 2
    vision_spatial_merge_size: int = 2
    vision_num_position_embeddings: int = 2304
    vision_out_hidden_size: int = 2560

    vlm_num_layers: int = 32
    vlm_hidden_size: int = 2560
    vlm_intermediate_size: int = 9216
    vlm_num_attention_heads: int = 16
    vlm_num_key_value_heads: int = 4
    vlm_head_dim: int = 256
    vlm_vocab_size: int = 248320
    vlm_rms_norm_eps: float = 1e-6
    vlm_rope_theta: float = 10000000.0
    vlm_partial_rotary_factor: float = 0.25
    vlm_mrope_section: tuple[int, int, int] = (11, 11, 10)
    vlm_linear_conv_kernel_dim: int = 4
    vlm_linear_num_key_heads: int = 16
    vlm_linear_num_value_heads: int = 32
    vlm_linear_key_head_dim: int = 128
    vlm_linear_value_head_dim: int = 128
    vlm_layer_types: tuple[str, ...] = tuple(
        "full_attention" if i % 4 == 3 else "linear_attention" for i in range(32)
    )
    prefix_layer_indices: tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31)

    action_num_layers: int = 8
    action_hidden_size: int = 2048
    action_intermediate_size: int = 8192
    action_num_attention_heads: int = 16
    action_num_key_value_heads: int = 4
    action_head_dim: int = 256
    action_rms_norm_eps: float = 1e-6
    action_rope_theta: float = 10000000.0
    action_partial_rotary_factor: float = 0.25
    action_dim: int = 64
    chunk_size: int = 50
    eos_token_id: int = _STOP_TOKEN_ID

    @classmethod
    def from_config_dict(cls, cfg: dict[str, Any]) -> DM1FlashArchConfig:
        vlm = cfg["vlm_config"]
        vis = vlm["vision_config"]
        txt = vlm["text_config"]
        act = cfg["action_config"]
        txt_rope = txt.get("rope_parameters", {})
        act_rope = act.get("rope_parameters", {})
        mrope_sec = tuple(int(x) for x in txt_rope.get("mrope_section", (11, 11, 10)))
        if len(mrope_sec) != 3:
            raise ValueError(f"Expected 3 mrope_section values, got {mrope_sec}")
        return cls(
            vision_depth=int(vis["depth"]),
            vision_hidden_size=int(vis["hidden_size"]),
            vision_intermediate_size=int(vis["intermediate_size"]),
            vision_num_heads=int(vis["num_heads"]),
            vision_patch_size=int(vis["patch_size"]),
            vision_temporal_patch_size=int(vis["temporal_patch_size"]),
            vision_spatial_merge_size=int(vis["spatial_merge_size"]),
            vision_num_position_embeddings=int(vis["num_position_embeddings"]),
            vision_out_hidden_size=int(vis["out_hidden_size"]),
            vlm_num_layers=int(txt["num_hidden_layers"]),
            vlm_hidden_size=int(txt["hidden_size"]),
            vlm_intermediate_size=int(txt["intermediate_size"]),
            vlm_num_attention_heads=int(txt["num_attention_heads"]),
            vlm_num_key_value_heads=int(txt["num_key_value_heads"]),
            vlm_head_dim=int(txt["head_dim"]),
            vlm_vocab_size=int(txt["vocab_size"]),
            vlm_rms_norm_eps=float(txt.get("rms_norm_eps", 1e-6)),
            vlm_rope_theta=float(txt_rope.get("rope_theta", 10000000.0)),
            vlm_partial_rotary_factor=float(
                txt_rope.get(
                    "partial_rotary_factor", txt.get("partial_rotary_factor", 0.25)
                )
            ),
            vlm_mrope_section=mrope_sec,
            vlm_linear_conv_kernel_dim=int(txt["linear_conv_kernel_dim"]),
            vlm_linear_num_key_heads=int(txt["linear_num_key_heads"]),
            vlm_linear_num_value_heads=int(txt["linear_num_value_heads"]),
            vlm_linear_key_head_dim=int(txt["linear_key_head_dim"]),
            vlm_linear_value_head_dim=int(txt["linear_value_head_dim"]),
            vlm_layer_types=tuple(txt["layer_types"]),
            prefix_layer_indices=tuple(int(i) for i in cfg["prefix_layer_indices"]),
            action_num_layers=int(act["num_hidden_layers"]),
            action_hidden_size=int(act["hidden_size"]),
            action_intermediate_size=int(act["intermediate_size"]),
            action_num_attention_heads=int(act["num_attention_heads"]),
            action_num_key_value_heads=int(act["num_key_value_heads"]),
            action_head_dim=int(act["head_dim"]),
            action_rms_norm_eps=float(act.get("rms_norm_eps", 1e-6)),
            action_rope_theta=float(act_rope.get("rope_theta", 10000000.0)),
            action_partial_rotary_factor=float(
                act_rope.get(
                    "partial_rotary_factor", act.get("partial_rotary_factor", 0.25)
                )
            ),
            action_dim=int(cfg["action_dim"]),
            chunk_size=int(cfg["chunk_size"]),
            eos_token_id=int(cfg.get("eos_token_id", _STOP_TOKEN_ID)),
        )


def _offset_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype | None = None,
    weight_compute: torch.Tensor | None = None,
) -> torch.Tensor:
    target_dtype = out_dtype if out_dtype is not None else x.dtype
    if (
        _sgl_kernel is not None
        and x.device.type == "cuda"
        and target_dtype == torch.bfloat16
    ):
        x_2d = x.to(torch.bfloat16).reshape(-1, x.shape[-1]).contiguous()
        w_bf16 = (
            weight_compute
            if weight_compute is not None
            else weight.to(torch.bfloat16).contiguous()
        )
        return _sgl_kernel.gemma_rmsnorm(x_2d, w_bf16, eps).view(x.shape)
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv * (1.0 + weight.float())
    return y.to(target_dtype)


def _apply_partial_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int
) -> torch.Tensor:
    half = rotary_dim // 2
    x_rot = x[..., :rotary_dim].float()
    x0 = x_rot[..., :half]
    x1 = x_rot[..., half:]
    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin
    out = torch.cat((y0, y1), dim=-1).to(x.dtype)
    if rotary_dim == x.shape[-1]:
        return out
    return torch.cat((out, x[..., rotary_dim:]), dim=-1)


def _interleaved_mrope_cos_sin(
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_section: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    rotary_half = inv_freq.shape[0]
    axes = positions.float()
    selected = axes[0].unsqueeze(1).expand(-1, rotary_half).clone()
    h_end = min(rotary_half, 1 + 3 * mrope_section[1])
    w_end = min(rotary_half, 2 + 3 * mrope_section[2])
    selected[:, 1:h_end:3] = axes[1].unsqueeze(1)
    selected[:, 2:w_end:3] = axes[2].unsqueeze(1)
    angles = selected * inv_freq.unsqueeze(0)
    return angles.cos(), angles.sin()


def _merge_order(
    grid: torch.Tensor, height: int, width: int, merge: int
) -> torch.Tensor:
    return (
        grid.view(height // merge, merge, width // merge, merge)
        .permute(0, 2, 1, 3)
        .reshape(height * width)
    )


def _tp_all_reduce(x: torch.Tensor, tp_size: int, tp_group: Any = None) -> torch.Tensor:
    if tp_size <= 1:
        return x
    if tp_group is not None:
        return tp_group.all_reduce(x)
    from sglang.multimodal_gen.runtime.distributed.communication_op import (
        tensor_model_parallel_all_reduce,
    )

    return tensor_model_parallel_all_reduce(x)


def _tp_all_gather(
    x: torch.Tensor, dim: int, tp_size: int, tp_group: Any = None
) -> torch.Tensor:
    if tp_size <= 1:
        return x
    if tp_group is not None:
        return tp_group.all_gather(x, dim)
    from sglang.multimodal_gen.runtime.distributed.communication_op import (
        tensor_model_parallel_all_gather,
    )

    return tensor_model_parallel_all_gather(x, dim)


def kv_shard_spec(
    num_kv_heads: int, tp_size: int, tp_rank: int
) -> tuple[int, int, int]:
    """Return (local_kv_heads, kv_start, kv_end) supporting both sharded and replicated GQA."""
    if num_kv_heads >= tp_size:
        if num_kv_heads % tp_size != 0:
            raise ValueError(
                f"tp_size={tp_size} must divide num_kv_heads={num_kv_heads}"
            )
        local_kv = num_kv_heads // tp_size
        return local_kv, tp_rank * local_kv, (tp_rank + 1) * local_kv
    if tp_size % num_kv_heads != 0:
        raise ValueError(
            f"tp_size={tp_size} must be a multiple of num_kv_heads={num_kv_heads}"
        )
    kv_idx = tp_rank // (tp_size // num_kv_heads)
    return 1, kv_idx, kv_idx + 1


def validate_arch_tp_size(cfg: DM1FlashArchConfig, tp_size: int) -> None:
    """Validate that tp_size cleanly divides all sharded DM1FlashArchConfig dimensions."""
    validate_dm1_flash_tp_dims(
        tp_size,
        vlm_linear_num_key_heads=cfg.vlm_linear_num_key_heads,
        vlm_linear_num_value_heads=cfg.vlm_linear_num_value_heads,
        vlm_num_attention_heads=cfg.vlm_num_attention_heads,
        vlm_num_key_value_heads=cfg.vlm_num_key_value_heads,
        vlm_intermediate_size=cfg.vlm_intermediate_size,
        vlm_vocab_size=cfg.vlm_vocab_size,
        action_num_attention_heads=cfg.action_num_attention_heads,
        action_num_key_value_heads=cfg.action_num_key_value_heads,
        action_intermediate_size=cfg.action_intermediate_size,
    )


class _VisionBlock(nn.Module):
    def __init__(self, cfg: DM1FlashArchConfig) -> None:
        super().__init__()
        self.num_heads = cfg.vision_num_heads
        self.head_dim = cfg.vision_hidden_size // cfg.vision_num_heads
        self.norm1 = nn.LayerNorm(cfg.vision_hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(cfg.vision_hidden_size, eps=1e-6)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(
            cfg.vision_hidden_size, 3 * cfg.vision_hidden_size, bias=True
        )
        self.attn.proj = nn.Linear(
            cfg.vision_hidden_size, cfg.vision_hidden_size, bias=True
        )
        self.mlp = nn.Module()
        self.mlp.linear_fc1 = nn.Linear(
            cfg.vision_hidden_size, cfg.vision_intermediate_size, bias=True
        )
        self.mlp.linear_fc2 = nn.Linear(
            cfg.vision_intermediate_size, cfg.vision_hidden_size, bias=True
        )

    def forward(
        self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        segments, spatial, width = hidden.shape
        compute_dtype = self.attn.qkv.weight.dtype
        normed = F.layer_norm(
            hidden.float(),
            (width,),
            self.norm1.weight.float(),
            self.norm1.bias.float(),
            1e-6,
        ).to(compute_dtype)
        qkv = self.attn.qkv(normed).view(
            segments, spatial, 3, self.num_heads, self.head_dim
        )
        q = _apply_vision_rope(qkv[:, :, 0], cos, sin).transpose(1, 2)
        k = _apply_vision_rope(qkv[:, :, 1], cos, sin).transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=False, scale=self.head_dim**-0.5
        )
        attended = attn.transpose(1, 2).reshape(segments, spatial, width)
        residual = hidden + self.attn.proj(attended).float()
        normed2 = F.layer_norm(
            residual,
            (width,),
            self.norm2.weight.float(),
            self.norm2.bias.float(),
            1e-6,
        ).to(compute_dtype)
        mlp_out = self.mlp.linear_fc2(
            F.gelu(self.mlp.linear_fc1(normed2), approximate="tanh")
        )
        return residual + mlp_out.float()


def _apply_vision_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    half = x.shape[-1] // 2
    xf = x.float()
    rotated = torch.cat((-xf[..., half:], xf[..., :half]), dim=-1)
    return (xf * cos + rotated * sin).to(x.dtype)


class DM1VisionEncoder(nn.Module):
    """Exact Qwen3.5 ViT matching DM1-Flash patchification and per-window SDPA."""

    def __init__(
        self,
        cfg: DM1FlashArchConfig,
        *,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Any = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.tp_group = tp_group
        self.patch_size = cfg.vision_patch_size
        self.temporal_patch = cfg.vision_temporal_patch_size
        self.merge_size = cfg.vision_spatial_merge_size
        self.pos_side = int(round(cfg.vision_num_position_embeddings**0.5))

        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv3d(
            3,
            cfg.vision_hidden_size,
            kernel_size=(self.temporal_patch, self.patch_size, self.patch_size),
            stride=(self.temporal_patch, self.patch_size, self.patch_size),
            bias=True,
        )
        self.pos_embed = nn.Embedding(
            cfg.vision_num_position_embeddings, cfg.vision_hidden_size
        )
        self.blocks = nn.ModuleList(
            [_VisionBlock(cfg) for _ in range(cfg.vision_depth)]
        )
        merged_dim = cfg.vision_hidden_size * (self.merge_size**2)
        self.merger = nn.Module()
        self.merger.norm = nn.LayerNorm(cfg.vision_hidden_size, eps=1e-6)
        self.merger.linear_fc1 = nn.Linear(merged_dim, merged_dim, bias=True)
        self.merger.linear_fc2 = nn.Linear(
            merged_dim, cfg.vision_out_hidden_size, bias=True
        )
        self.init_buffers(self.pos_embed.weight.device)
        self._pos_cache: dict[
            tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}

    def init_buffers(self, device: torch.device) -> None:
        head_dim = self.cfg.vision_hidden_size // self.cfg.vision_num_heads
        inv_freq = 1.0 / (
            10000.0
            ** (
                torch.arange(0, head_dim // 2, 2, dtype=torch.float32, device=device)
                / (head_dim // 2)
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _positions(
        self, grid_h: int, grid_w: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (grid_h, grid_w)
        cached = self._pos_cache.get(key)
        device = self.pos_embed.weight.device
        if cached is not None and cached[0].device == device:
            return cached
        side = self.pos_side
        merge = self.merge_size
        y = torch.linspace(0, side - 1, grid_h, dtype=torch.float32).unsqueeze(1)
        x = torch.linspace(0, side - 1, grid_w, dtype=torch.float32).unsqueeze(0)
        y0 = y.long()
        x0 = x.long()
        y1 = (y0 + 1).clamp(max=side - 1)
        x1 = (x0 + 1).clamp(max=side - 1)
        dy = y - y0
        dx = x - x0
        index = torch.stack(
            (
                _merge_order(y0 * side + x0, grid_h, grid_w, merge),
                _merge_order(y0 * side + x1, grid_h, grid_w, merge),
                _merge_order(y1 * side + x0, grid_h, grid_w, merge),
                _merge_order(y1 * side + x1, grid_h, grid_w, merge),
            )
        ).to(device)
        frac = torch.stack(
            (
                _merge_order((1.0 - dy) * (1.0 - dx), grid_h, grid_w, merge),
                _merge_order((1.0 - dy) * dx, grid_h, grid_w, merge),
                _merge_order(dy * (1.0 - dx), grid_h, grid_w, merge),
                _merge_order(dy * dx, grid_h, grid_w, merge),
            )
        ).to(device)
        table = self.pos_embed.weight.float()
        corners = F.embedding(index, table) * frac.unsqueeze(-1)
        learned = corners[0] + corners[1] + corners[2] + corners[3]

        y_pos = (
            torch.arange(grid_h, dtype=torch.float32)
            .unsqueeze(1)
            .expand(grid_h, grid_w)
        )
        x_pos = (
            torch.arange(grid_w, dtype=torch.float32)
            .unsqueeze(0)
            .expand(grid_h, grid_w)
        )
        inv = self.inv_freq.to(device)
        y_ang = torch.outer(_merge_order(y_pos, grid_h, grid_w, merge).to(device), inv)
        x_ang = torch.outer(_merge_order(x_pos, grid_h, grid_w, merge).to(device), inv)
        angle = torch.cat((y_ang, x_ang, y_ang, x_ang), dim=-1)
        cos = angle.cos().unsqueeze(1)
        sin = angle.sin().unsqueeze(1)
        if len(self._pos_cache) >= 16:
            self._pos_cache.pop(next(iter(self._pos_cache)))
        self._pos_cache[key] = (learned, cos, sin)
        return learned, cos, sin

    def _encode_local_tubelets(self, frames: torch.Tensor) -> torch.Tensor:
        segments = frames.shape[0]
        grid_h = frames.shape[-2] // self.patch_size
        grid_w = frames.shape[-1] // self.patch_size
        merge = self.merge_size
        compute_dtype = self.patch_embed.proj.weight.dtype
        normalized = (frames.float() - 127.5) / 127.5
        patches = (
            normalized.reshape(
                segments,
                self.temporal_patch,
                3,
                grid_h // merge,
                merge,
                self.patch_size,
                grid_w // merge,
                merge,
                self.patch_size,
            )
            .permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
            .reshape(
                segments * grid_h * grid_w,
                3,
                self.temporal_patch,
                self.patch_size,
                self.patch_size,
            )
            .to(compute_dtype)
        )
        projected = F.conv3d(
            patches,
            self.patch_embed.proj.weight,
            self.patch_embed.proj.bias,
            stride=(self.temporal_patch, self.patch_size, self.patch_size),
        )
        learned, cos, sin = self._positions(grid_h, grid_w)
        hidden = projected.view(
            segments, grid_h * grid_w, self.cfg.vision_hidden_size
        ).float() + learned.unsqueeze(0)
        for block in self.blocks:
            hidden = block(hidden, cos, sin)
        merged_in = (
            F.layer_norm(
                hidden,
                (self.cfg.vision_hidden_size,),
                self.merger.norm.weight.float(),
                self.merger.norm.bias.float(),
                1e-6,
            )
            .view(-1, self.cfg.vision_hidden_size * (merge**2))
            .to(compute_dtype)
        )
        return self.merger.linear_fc2(
            F.gelu(self.merger.linear_fc1(merged_in))
        ).contiguous()

    def gather_tubelets(self, local: torch.Tensor) -> torch.Tensor:
        """Collect every rank's equally sized tubelet features in rank order."""
        # Every rank holds the whole ViT and encodes its own tubelets, so one gather
        # replaces 49 all-reduces per forward.
        return _tp_all_gather(
            local, dim=0, tp_size=self.tp_size, tp_group=self.tp_group
        )


def _pytorch_chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    q = q.transpose(1, 2).float()
    k = k.transpose(1, 2).float()
    v = v.transpose(1, 2).float()
    beta = beta.transpose(1, 2).float()
    g = g.transpose(1, 2).float()
    batch, heads, length, key_dim = k.shape
    val_dim = v.shape[-1]
    q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * (key_dim**-0.5)
    k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)

    pad = (chunk_size - length % chunk_size) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        beta = F.pad(beta, (0, pad))
        g = F.pad(g, (0, pad))

    num_chunks = (length + pad) // chunk_size
    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = [
        x.reshape(batch, heads, num_chunks, chunk_size, x.shape[-1])
        for x in (q, k, k_beta, v_beta)
    ]
    g = g.reshape(batch, heads, num_chunks, chunk_size).cumsum(dim=3)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(
        1
    )
    decay = (g.unsqueeze(4) - g.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()
    eye = torch.eye(chunk_size, dtype=torch.float32, device=q.device)
    system = eye + ((k_beta @ k.transpose(-1, -2)) * decay).tril(-1)
    intra = (q @ k.transpose(-1, -2)) * decay
    decayed_k_beta = k_beta * g.exp().unsqueeze(-1)
    values = torch.linalg.solve_triangular(
        system, v_beta, upper=False, unitriangular=True
    )
    k_cumdecay = torch.linalg.solve_triangular(
        system, decayed_k_beta, upper=False, unitriangular=True
    )

    state = torch.zeros(
        batch, heads, key_dim, val_dim, dtype=torch.float32, device=q.device
    )
    output = torch.zeros_like(values)
    q_scaled = q * g.exp().unsqueeze(-1)
    for i in range(num_chunks):
        chunk_len = min(chunk_size, length - i * chunk_size)
        g_chunk = g[:, :, i]
        v_new = values[:, :, i] - k_cumdecay[:, :, i] @ state
        inter = q_scaled[:, :, i] @ state
        output[:, :, i] = inter + intra[:, :, i] @ v_new
        if chunk_len == chunk_size:
            g_last = g_chunk[..., -1:]
            k_dec = k[:, :, i] * (g_last - g_chunk).exp().unsqueeze(-1)
            state = state * g_last.exp().unsqueeze(-1) + k_dec.transpose(-1, -2) @ v_new
        else:
            g_last = g_chunk[..., chunk_len - 1 : chunk_len]
            k_dec = k[:, :, i, :chunk_len] * (
                g_last - g_chunk[..., :chunk_len]
            ).exp().unsqueeze(-1)
            state = (
                state * g_last.exp().unsqueeze(-1)
                + k_dec.transpose(-1, -2) @ v_new[:, :, :chunk_len]
            )
    out = output.reshape(batch, heads, -1, val_dim)[:, :, :length].transpose(1, 2)
    return out, state[0]


def _gated_delta_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if q.device.type == "cuda" and q.dtype == torch.bfloat16:
        from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule

        length = q.shape[1]
        heads = v.shape[2]
        key_dim = k.shape[-1]
        val_dim = v.shape[-1]
        state_vk = torch.zeros(
            (1, heads, val_dim, key_dim), dtype=torch.float32, device=q.device
        )
        cu_seqlens = torch.tensor([0, length], dtype=torch.long, device=q.device)
        indices = torch.zeros((1,), dtype=torch.long, device=q.device)
        out, _, _ = chunk_gated_delta_rule(
            q=q.contiguous(),
            k=k.contiguous(),
            v=v.contiguous(),
            g=g.float().contiguous(),
            beta=beta.to(q.dtype).contiguous(),
            scale=key_dim**-0.5,
            initial_state=state_vk,
            initial_state_indices=indices,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=True,
            inplace_update=True,
        )
        return out, state_vk
    out, state_kv = _pytorch_chunk_gated_delta_rule(q, k, v, g, beta)
    return out.to(q.dtype), state_kv.transpose(-1, -2).unsqueeze(0).contiguous()


def _gated_delta_decode_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state_kv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    qf = q.float()
    kf = k.float()
    vf = v.float()
    key_dim = kf.shape[-1]
    qf = qf * torch.rsqrt(qf.pow(2).sum(-1, keepdim=True) + 1e-6) * (key_dim**-0.5)
    kf = kf * torch.rsqrt(kf.pow(2).sum(-1, keepdim=True) + 1e-6)
    decay = g.float().exp().unsqueeze(-1).unsqueeze(-1)
    state_kv = state_kv * decay
    pred = torch.einsum("hkv,hk->hv", state_kv, kf)
    update = beta.float().unsqueeze(-1) * (vf - pred)
    state_kv = state_kv + torch.einsum("hk,hv->hkv", kf, update)
    out = torch.einsum("hkv,hk->hv", state_kv, qf)
    return out.to(q.dtype), state_kv


class _DM1GatedDeltaNet(nn.Module):
    def __init__(
        self,
        cfg: DM1FlashArchConfig,
        *,
        tp_size: int = 1,
        tp_group: Any = None,
    ) -> None:
        super().__init__()
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.num_k_heads = cfg.vlm_linear_num_key_heads // tp_size
        self.num_v_heads = cfg.vlm_linear_num_value_heads // tp_size
        self.head_k_dim = cfg.vlm_linear_key_head_dim
        self.head_v_dim = cfg.vlm_linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_kernel = cfg.vlm_linear_conv_kernel_dim
        self.rms_norm_eps = cfg.vlm_rms_norm_eps
        conv_dim = 2 * self.key_dim + self.value_dim

        self.in_proj_qkv = nn.Linear(cfg.vlm_hidden_size, conv_dim, bias=False)
        self.in_proj_z = nn.Linear(cfg.vlm_hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(cfg.vlm_hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(cfg.vlm_hidden_size, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            conv_dim,
            conv_dim,
            self.conv_kernel,
            groups=conv_dim,
            padding=self.conv_kernel - 1,
            bias=False,
        )
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads))
        self.dt_bias = nn.Parameter(torch.empty(self.num_v_heads))
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.empty(self.head_v_dim))
        self.out_proj = nn.Linear(self.value_dim, cfg.vlm_hidden_size, bias=False)
        self._packed_in_proj: torch.Tensor | None = None
        self._conv_weight_2d: torch.Tensor | None = None
        self._norm_weight_compute: torch.Tensor | None = None

    @torch.no_grad()
    def pack_weights(self) -> None:
        conv_dim = 2 * self.key_dim + self.value_dim
        packed = torch.cat(
            (
                self.in_proj_qkv.weight.data,
                self.in_proj_z.weight.data,
                self.in_proj_b.weight.data,
                self.in_proj_a.weight.data,
            ),
            dim=0,
        ).contiguous()
        self._packed_in_proj = packed
        o1 = conv_dim
        o2 = o1 + self.value_dim
        o3 = o2 + self.num_v_heads
        self.in_proj_qkv.weight = nn.Parameter(packed[:o1], requires_grad=False)
        self.in_proj_z.weight = nn.Parameter(packed[o1:o2], requires_grad=False)
        self.in_proj_b.weight = nn.Parameter(packed[o2:o3], requires_grad=False)
        self.in_proj_a.weight = nn.Parameter(packed[o3:], requires_grad=False)
        self._conv_weight_2d = (
            self.conv1d.weight.data.squeeze(1)
            .to(self.out_proj.weight.dtype)
            .contiguous()
        )
        self._norm_weight_compute = self.norm.weight.data.to(
            self.out_proj.weight.dtype
        ).contiguous()

    def _project_inputs(
        self, normed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._packed_in_proj is not None:
            all_proj = F.linear(normed, self._packed_in_proj)
            conv_dim = 2 * self.key_dim + self.value_dim
            return all_proj.split(
                [conv_dim, self.value_dim, self.num_v_heads, self.num_v_heads],
                dim=-1,
            )
        return (
            self.in_proj_qkv(normed),
            self.in_proj_z(normed),
            self.in_proj_b(normed),
            self.in_proj_a(normed),
        )

    def _gated_norm(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if x.device.type == "cuda" and self.out_proj.weight.dtype == torch.bfloat16:
            from sglang.kernels.ops.attention.fla.fused_norm_gate import rms_norm_gated

            w = (
                self._norm_weight_compute
                if self._norm_weight_compute is not None
                else self.norm.weight.to(torch.bfloat16).contiguous()
            )
            return rms_norm_gated(
                x.reshape(-1, self.head_v_dim).contiguous(),
                z.reshape(-1, self.head_v_dim).contiguous(),
                w,
                None,
                activation="silu",
                eps=self.rms_norm_eps,
            ).view(x.shape)
        xf = x.float()
        norm = xf * torch.rsqrt(
            xf.pow(2).mean(dim=-1, keepdim=True) + self.rms_norm_eps
        )
        zf = z.float()
        out = norm * self.norm.weight.float() * (zf * torch.sigmoid(zf))
        return out.to(self.out_proj.weight.dtype)

    def prefill(
        self, normed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        length = normed.shape[0]
        raw_qkv, raw_z, raw_b, raw_a = self._project_inputs(normed)
        tail_len = self.conv_kernel - 1
        if length >= tail_len:
            tail_2d = raw_qkv[-tail_len:]
        else:
            tail_2d = F.pad(raw_qkv, (0, 0, tail_len - length, 0))
        conv_tail = tail_2d.transpose(0, 1).unsqueeze(0).contiguous()
        conv_w = self.conv1d.weight.float()
        conv_out = F.conv1d(
            raw_qkv.float().transpose(0, 1).unsqueeze(0),
            conv_w,
            padding=tail_len,
            groups=raw_qkv.shape[-1],
        )[0, :, :length].transpose(0, 1)
        conv_out = F.silu(conv_out).to(raw_qkv.dtype)
        q, k, v = conv_out.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        repeats = self.num_v_heads // self.num_k_heads
        q = q.view(1, length, self.num_k_heads, self.head_k_dim).repeat_interleave(
            repeats, dim=2
        )
        k = k.view(1, length, self.num_k_heads, self.head_k_dim).repeat_interleave(
            repeats, dim=2
        )
        v = v.view(1, length, self.num_v_heads, self.head_v_dim)
        beta = torch.sigmoid(raw_b.float()).unsqueeze(0)
        a_val = raw_a.float() + self.dt_bias.float()
        g = (-self.A_log.float().exp() * F.softplus(a_val)).unsqueeze(0)
        core, state_vk = _gated_delta_prefill(q, k, v, g, beta)
        z = raw_z.view(length, self.num_v_heads, self.head_v_dim)
        gated = self._gated_norm(core[0], z).reshape(length, self.value_dim)
        return (
            _tp_all_reduce(self.out_proj(gated), self.tp_size, self.tp_group),
            state_vk,
            conv_tail,
        )

    def decode_step_inplace(
        self,
        normed: torch.Tensor,
        state_vk: torch.Tensor,
        conv_tail: torch.Tensor,
        *,
        out_buf: torch.Tensor | None = None,
        ssm_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raw_qkv, raw_z, raw_b, raw_a = self._project_inputs(normed)
        if (
            _sgl_kernel is not None
            and normed.device.type == "cuda"
            and normed.dtype == torch.bfloat16
        ):
            from sglang.kernels.ops.attention.fla.fused_recurrent import (
                fused_recurrent_gated_delta_rule_packed_decode,
            )

            conv_w = (
                self._conv_weight_2d
                if self._conv_weight_2d is not None
                else self.conv1d.weight.squeeze(1).to(normed.dtype).contiguous()
            )
            raw_3d = raw_qkv.unsqueeze(-1).contiguous()
            _sgl_kernel.causal_conv1d_update(
                raw_3d, conv_tail, conv_w, None, True, None, None, -1
            )
            if out_buf is None:
                out_buf = torch.empty(
                    (1, 1, self.num_v_heads, self.head_v_dim),
                    dtype=normed.dtype,
                    device=normed.device,
                )
            if ssm_idx is None:
                ssm_idx = torch.zeros((1,), dtype=torch.long, device=normed.device)
            fused_recurrent_gated_delta_rule_packed_decode(
                raw_3d.squeeze(-1),
                raw_a.contiguous(),
                raw_b.contiguous(),
                self.A_log,
                self.dt_bias,
                self.head_k_dim**-0.5,
                state_vk,
                out_buf,
                ssm_idx,
                use_qk_l2norm_in_kernel=True,
            )
            z = raw_z.view(self.num_v_heads, self.head_v_dim)
            gated = self._gated_norm(out_buf[0, 0], z).reshape(1, self.value_dim)
            return _tp_all_reduce(self.out_proj(gated), self.tp_size, self.tp_group)

        tail_2d = conv_tail[0].transpose(0, 1)
        window = torch.cat((tail_2d, raw_qkv), dim=0)
        conv_tail.copy_(window[1:].transpose(0, 1).unsqueeze(0))
        conv_w = self.conv1d.weight.squeeze(1).transpose(0, 1).float()
        conv_acc = (window.float() * conv_w).sum(dim=0)
        conv_out = (conv_acc * torch.sigmoid(conv_acc)).to(raw_qkv.dtype)
        q, k, v = conv_out.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        repeats = self.num_v_heads // self.num_k_heads
        q = q.view(self.num_k_heads, self.head_k_dim).repeat_interleave(repeats, dim=0)
        k = k.view(self.num_k_heads, self.head_k_dim).repeat_interleave(repeats, dim=0)
        v = v.view(self.num_v_heads, self.head_v_dim)
        beta = torch.sigmoid(raw_b[0].float())
        a_val = raw_a[0].float() + self.dt_bias.float()
        g = -self.A_log.float().exp() * F.softplus(a_val)
        core, next_kv = _gated_delta_decode_step(
            q, k, v, g, beta, state_vk[0].transpose(-1, -2)
        )
        state_vk[0].copy_(next_kv.transpose(-1, -2))
        z = raw_z.view(self.num_v_heads, self.head_v_dim)
        gated = self._gated_norm(core, z).reshape(1, self.value_dim)
        return _tp_all_reduce(self.out_proj(gated), self.tp_size, self.tp_group)


class _DM1FullAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        rotary_dim: int,
        *,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Any = None,
    ) -> None:
        super().__init__()
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.num_heads = num_heads // tp_size
        self.num_kv_heads, _, _ = kv_shard_spec(num_kv_heads, tp_size, tp_rank)
        self.head_dim = head_dim
        self.rms_norm_eps = rms_norm_eps
        self.rotary_dim = rotary_dim
        self.q_proj = nn.Linear(hidden_size, 2 * self.num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = nn.Module()
        self.q_norm.weight = nn.Parameter(torch.empty(head_dim))
        self.k_norm = nn.Module()
        self.k_norm.weight = nn.Parameter(torch.empty(head_dim))
        self._packed_qkv: torch.Tensor | None = None
        self._q_norm_w_compute: torch.Tensor | None = None
        self._k_norm_w_compute: torch.Tensor | None = None

    @torch.no_grad()
    def pack_weights(self) -> None:
        q_dim = 2 * self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        packed = torch.cat(
            (self.q_proj.weight.data, self.k_proj.weight.data, self.v_proj.weight.data),
            dim=0,
        ).contiguous()
        self._packed_qkv = packed
        self.q_proj.weight = nn.Parameter(packed[:q_dim], requires_grad=False)
        self.k_proj.weight = nn.Parameter(
            packed[q_dim : q_dim + kv_dim], requires_grad=False
        )
        self.v_proj.weight = nn.Parameter(packed[q_dim + kv_dim :], requires_grad=False)
        dtype = self.o_proj.weight.dtype
        self._q_norm_w_compute = self.q_norm.weight.data.to(dtype).contiguous()
        self._k_norm_w_compute = self.k_norm.weight.data.to(dtype).contiguous()

    def _project_kv(
        self, normed: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        length = normed.shape[0]
        k = self.k_proj(normed).view(length, self.num_kv_heads, self.head_dim)
        v = self.v_proj(normed).view(length, self.num_kv_heads, self.head_dim)
        k = _offset_rmsnorm(
            k,
            self.k_norm.weight,
            self.rms_norm_eps,
            weight_compute=self._k_norm_w_compute,
        )
        k = _apply_partial_rope(k, cos.unsqueeze(1), sin.unsqueeze(1), self.rotary_dim)
        return k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)

    def _project_qkv_gate(
        self, normed: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        length = normed.shape[0]
        if self._packed_qkv is not None:
            q_dim = 2 * self.num_heads * self.head_dim
            kv_dim = self.num_kv_heads * self.head_dim
            qkv = F.linear(normed, self._packed_qkv)
            qg_raw, k_raw, v_raw = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
        else:
            qg_raw = self.q_proj(normed)
            k_raw = self.k_proj(normed)
            v_raw = self.v_proj(normed)
        qg = qg_raw.view(length, self.num_heads, 2, self.head_dim)
        q = _offset_rmsnorm(
            qg[:, :, 0],
            self.q_norm.weight,
            self.rms_norm_eps,
            weight_compute=self._q_norm_w_compute,
        )
        q = _apply_partial_rope(q, cos.unsqueeze(1), sin.unsqueeze(1), self.rotary_dim)
        k = k_raw.view(length, self.num_kv_heads, self.head_dim)
        k = _offset_rmsnorm(
            k,
            self.k_norm.weight,
            self.rms_norm_eps,
            weight_compute=self._k_norm_w_compute,
        )
        k = _apply_partial_rope(k, cos.unsqueeze(1), sin.unsqueeze(1), self.rotary_dim)
        v = v_raw.view(length, self.num_kv_heads, self.head_dim)
        return (
            q.transpose(0, 1).unsqueeze(0),
            qg[:, :, 1],
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
        )

    def prefill(
        self,
        normed: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        *,
        kv_only: bool = False,
    ) -> torch.Tensor | None:
        length = normed.shape[0]
        if kv_only:
            k, v = self._project_kv(normed, cos, sin)
            k_cache[:, :, :length, :].copy_(k)
            v_cache[:, :, :length, :].copy_(v)
            return None
        q, gate, k, v = self._project_qkv_gate(normed, cos, sin)
        k_cache[:, :, :length, :].copy_(k)
        v_cache[:, :, :length, :].copy_(v)
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=0.0,
            is_causal=True,
            scale=self.head_dim**-0.5,
            enable_gqa=True,
        )
        out = attn[0].transpose(0, 1) * torch.sigmoid(gate.float()).to(attn.dtype)
        return _tp_all_reduce(
            self.o_proj(out.reshape(length, self.num_heads * self.head_dim)),
            self.tp_size,
            self.tp_group,
        )

    def _triton_decode_attn(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        slot_tensor: torch.Tensor,
    ) -> torch.Tensor:
        q_c = q.contiguous()
        attn = torch.empty_like(q_c)
        num_splits = 8
        mid_o = torch.empty(
            (self.num_heads, num_splits, self.head_dim),
            dtype=torch.float32,
            device=q.device,
        )
        mid_lse = torch.empty(
            (self.num_heads, num_splits), dtype=torch.float32, device=q.device
        )
        _dm1_gqa_splitk_stage1[(self.num_heads, num_splits)](
            q_c,
            k_cache,
            v_cache,
            slot_tensor,
            mid_o,
            mid_lse,
            q_c.stride(1),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(1),
            v_cache.stride(2),
            mid_o.stride(0),
            mid_o.stride(1),
            mid_lse.stride(0),
            self.head_dim**-0.5,
            GQA_GROUP=self.num_heads // self.num_kv_heads,
            D_HEAD=self.head_dim,
            BLOCK_N=32,
            NUM_SPLITS=num_splits,
        )
        _dm1_gqa_splitk_stage2[(self.num_heads,)](
            mid_o,
            mid_lse,
            attn,
            mid_o.stride(0),
            mid_o.stride(1),
            mid_lse.stride(0),
            attn.stride(1),
            D_HEAD=self.head_dim,
            NUM_SPLITS=num_splits,
        )
        return attn

    def _finish_decode(
        self,
        q: torch.Tensor,
        gate: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        *,
        slot_tensor: torch.Tensor | None = None,
        slot: int | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            _dm1_gqa_splitk_stage1 is not None
            and q.device.type == "cuda"
            and (self.head_dim & (self.head_dim - 1)) == 0
        ):
            st = (
                slot_tensor
                if slot_tensor is not None
                else torch.tensor([slot], dtype=torch.long, device=q.device)
            )
            attn = self._triton_decode_attn(q, k_cache, v_cache, st)
        else:
            ks = k_cache if slot is None else k_cache[:, :, : slot + 1, :]
            vs = v_cache if slot is None else v_cache[:, :, : slot + 1, :]
            attn = F.scaled_dot_product_attention(
                q,
                ks,
                vs,
                attn_mask=attn_mask,
                dropout_p=0.0,
                is_causal=False,
                scale=self.head_dim**-0.5,
                enable_gqa=True,
            )
        out = attn[0].transpose(0, 1) * torch.sigmoid(gate.float()).to(attn.dtype)
        return _tp_all_reduce(
            self.o_proj(out.reshape(1, self.num_heads * self.head_dim)),
            self.tp_size,
            self.tp_group,
        )

    def decode_step(
        self,
        normed: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        slot: int,
    ) -> torch.Tensor:
        q, gate, k, v = self._project_qkv_gate(normed, cos, sin)
        k_cache[:, :, slot : slot + 1, :].copy_(k)
        v_cache[:, :, slot : slot + 1, :].copy_(v)
        return self._finish_decode(q, gate, k_cache, v_cache, slot=slot)

    def decode_step_static(
        self,
        normed: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        slot_tensor: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Graph-capturable single-token decode over static [1, KV, 4096, D] caches."""
        q, gate, k, v = self._project_qkv_gate(normed, cos, sin)
        k_cache.index_copy_(2, slot_tensor, k)
        v_cache.index_copy_(2, slot_tensor, v)
        return self._finish_decode(
            q, gate, k_cache, v_cache, slot_tensor=slot_tensor, attn_mask=attn_mask
        )

    def action_attend(
        self,
        normed: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        prefix_k: torch.Tensor,
        prefix_v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Joint bidirectional attention from 50 action tokens to prefix KV plus self KV."""
        horizon = normed.shape[0]
        q, gate, sk, sv = self._project_qkv_gate(normed, cos, sin)
        full_k = torch.cat((prefix_k, sk), dim=2)
        full_v = torch.cat((prefix_v, sv), dim=2)
        attn = F.scaled_dot_product_attention(
            q,
            full_k,
            full_v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=self.head_dim**-0.5,
            enable_gqa=True,
        )
        out = attn[0].transpose(0, 1) * torch.sigmoid(gate.float()).to(attn.dtype)
        return _tp_all_reduce(
            self.o_proj(out.reshape(horizon, self.num_heads * self.head_dim)),
            self.tp_size,
            self.tp_group,
        )


class _SwiGLUMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        tp_size: int = 1,
        tp_group: Any = None,
    ) -> None:
        super().__init__()
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.local_inter = intermediate_size // tp_size
        self.gate_proj = nn.Linear(hidden_size, self.local_inter, bias=False)
        self.up_proj = nn.Linear(hidden_size, self.local_inter, bias=False)
        self.down_proj = nn.Linear(self.local_inter, hidden_size, bias=False)
        self._packed_gate_up: torch.Tensor | None = None

    @torch.no_grad()
    def pack_weights(self) -> None:
        packed = torch.cat(
            (self.gate_proj.weight.data, self.up_proj.weight.data), dim=0
        ).contiguous()
        self._packed_gate_up = packed
        self.gate_proj.weight = nn.Parameter(
            packed[: self.local_inter], requires_grad=False
        )
        self.up_proj.weight = nn.Parameter(
            packed[self.local_inter :], requires_grad=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._packed_gate_up is not None:
            gu = F.linear(x, self._packed_gate_up)
            if (
                _sgl_kernel is not None
                and x.device.type == "cuda"
                and x.dtype == torch.bfloat16
            ):
                act = torch.empty(
                    (x.shape[0], self.local_inter), dtype=x.dtype, device=x.device
                )
                _sgl_kernel.silu_and_mul(gu, act)
            else:
                gate, up = gu.split(self.local_inter, dim=-1)
                act = F.silu(gate.float()).to(x.dtype) * up
            return _tp_all_reduce(self.down_proj(act), self.tp_size, self.tp_group)
        out = self.down_proj(
            F.silu(self.gate_proj(x).float()).to(x.dtype) * self.up_proj(x)
        )
        return _tp_all_reduce(out, self.tp_size, self.tp_group)


class _DM1VlmLayer(nn.Module):
    def __init__(
        self,
        cfg: DM1FlashArchConfig,
        layer_idx: int,
        *,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Any = None,
    ) -> None:
        super().__init__()
        self.layer_type = cfg.vlm_layer_types[layer_idx]
        self.input_layernorm = nn.Module()
        self.input_layernorm.weight = nn.Parameter(torch.empty(cfg.vlm_hidden_size))
        self.post_attention_layernorm = nn.Module()
        self.post_attention_layernorm.weight = nn.Parameter(
            torch.empty(cfg.vlm_hidden_size)
        )
        if self.layer_type == "full_attention":
            rotary_dim = int(cfg.vlm_head_dim * cfg.vlm_partial_rotary_factor)
            self.self_attn = _DM1FullAttention(
                cfg.vlm_hidden_size,
                cfg.vlm_num_attention_heads,
                cfg.vlm_num_key_value_heads,
                cfg.vlm_head_dim,
                cfg.vlm_rms_norm_eps,
                rotary_dim,
                tp_size=tp_size,
                tp_rank=tp_rank,
                tp_group=tp_group,
            )
        elif self.layer_type == "linear_attention":
            self.linear_attn = _DM1GatedDeltaNet(
                cfg, tp_size=tp_size, tp_group=tp_group
            )
        else:
            raise ValueError(f"Unsupported DM1 VLM layer type: {self.layer_type}")
        self.mlp = _SwiGLUMLP(
            cfg.vlm_hidden_size,
            cfg.vlm_intermediate_size,
            tp_size=tp_size,
            tp_group=tp_group,
        )
        self._in_norm_w_compute: torch.Tensor | None = None
        self._post_norm_w_compute: torch.Tensor | None = None

    @torch.no_grad()
    def pack_weights(self) -> None:
        dtype = self.mlp.down_proj.weight.dtype
        self._in_norm_w_compute = self.input_layernorm.weight.data.to(
            dtype
        ).contiguous()
        self._post_norm_w_compute = self.post_attention_layernorm.weight.data.to(
            dtype
        ).contiguous()
        if self.layer_type == "full_attention":
            self.self_attn.pack_weights()
        else:
            self.linear_attn.pack_weights()
        self.mlp.pack_weights()


class DM1VlmBackbone(nn.Module):
    """32-layer hybrid Qwen3.5 VLM supporting prefill and greedy CoT decode."""

    def __init__(
        self,
        cfg: DM1FlashArchConfig,
        *,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Any = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.tp_group = tp_group
        self.embed_tokens = nn.Embedding(cfg.vlm_vocab_size, cfg.vlm_hidden_size)
        self.layers = nn.ModuleList(
            [
                _DM1VlmLayer(
                    cfg, i, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group
                )
                for i in range(cfg.vlm_num_layers)
            ]
        )
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.empty(cfg.vlm_hidden_size))
        self.init_buffers(self.embed_tokens.weight.device)
        # Set once every TP rank has compiled the SM90 decode kernels.
        self.fused_decode = False

    def init_buffers(self, device: torch.device) -> None:
        rotary_dim = int(self.cfg.vlm_head_dim * self.cfg.vlm_partial_rotary_factor)
        inv_freq = 1.0 / (
            self.cfg.vlm_rope_theta
            ** (
                torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device)
                / rotary_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _lm_head(self, final_hidden: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        eps = self.cfg.vlm_rms_norm_eps
        if self.fused_decode:
            return fused_lm_head(final_hidden, self.norm.weight, eps, w)
        normed = _offset_rmsnorm(
            final_hidden, self.norm.weight, eps, out_dtype=torch.float32
        )
        return F.linear(normed.to(w.dtype), w)

    def _predict_next_token_tensor(self, final_hidden: torch.Tensor) -> torch.Tensor:
        w = self.embed_tokens.weight
        if self.tp_size <= 1:
            return self._lm_head(final_hidden, w).argmax(dim=-1)
        local_vocab = self.cfg.vlm_vocab_size // self.tp_size
        v_start = self.tp_rank * local_vocab
        local_w = w[v_start : v_start + local_vocab]
        local_logits = self._lm_head(final_hidden, local_w)
        local_max_val, local_max_idx = local_logits.max(dim=-1)
        # Each rank fills one column with (value, token id), so summing gathers them.
        # FP32 holds the logits and token ids below 2**24 exactly.
        table = local_logits.new_zeros((2, self.tp_size), dtype=torch.float32)
        table[0, self.tp_rank] = local_max_val[0]
        table[1, self.tp_rank] = local_max_idx[0] + v_start
        table = _tp_all_reduce(table, self.tp_size, self.tp_group)
        best_rank = table[0].argmax(dim=0, keepdim=True)
        return table[1].index_select(0, best_rank).long()

    def _predict_next_token(self, final_hidden: torch.Tensor) -> int:
        return int(self._predict_next_token_tensor(final_hidden).item())

    def _fused_decode_layers(self, *args: Any) -> torch.Tensor:
        def all_reduce(x: torch.Tensor) -> torch.Tensor:
            return _tp_all_reduce(x, self.tp_size, self.tp_group)

        return fused_decode_layers(
            self, *args, all_reduce if self.tp_size > 1 else None
        )

    def prefill_only(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        img_idx: torch.Tensor,
        vid_idx: torch.Tensor,
        image_embeds: torch.Tensor,
        video_embeds: torch.Tensor,
        *,
        cot: bool,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
    ) -> tuple[
        torch.Tensor | None, list[torch.Tensor | None], list[torch.Tensor | None]
    ]:
        """Run VLM prefill, populate full-attention KV caches, and return initial token + recurrent states."""
        length = int(input_ids.shape[0])
        if length == 0 or length > _MAX_CONTEXT:
            raise ValueError(f"DM1 prompt length {length} outside [1, {_MAX_CONTEXT}]")
        hidden = self.embed_tokens(input_ids).float()
        if img_idx.numel() > 0:
            hidden.index_copy_(0, img_idx, image_embeds.float())
        if vid_idx.numel() > 0:
            hidden.index_copy_(0, vid_idx, video_embeds.float())

        cos, sin = _interleaved_mrope_cos_sin(
            positions, self.inv_freq, self.cfg.vlm_mrope_section
        )
        compute_dtype = self.layers[0].mlp.gate_proj.weight.dtype
        prefix_map = {
            idx: slot for slot, idx in enumerate(self.cfg.prefix_layer_indices)
        }
        recurrent_states: list[torch.Tensor | None] = [None] * self.cfg.vlm_num_layers
        conv_tails: list[torch.Tensor | None] = [None] * self.cfg.vlm_num_layers
        last_layer = self.cfg.vlm_num_layers - 1

        for idx, layer in enumerate(self.layers):
            normed = _offset_rmsnorm(
                hidden,
                layer.input_layernorm.weight,
                self.cfg.vlm_rms_norm_eps,
                out_dtype=compute_dtype,
                weight_compute=layer._in_norm_w_compute,
            )
            if layer.layer_type == "full_attention":
                kv_slot = prefix_map[idx]
                kv_only = (idx == last_layer) and not cot
                mixed = layer.self_attn.prefill(
                    normed,
                    cos,
                    sin,
                    k_caches[kv_slot],
                    v_caches[kv_slot],
                    kv_only=kv_only,
                )
                if kv_only:
                    return None, recurrent_states, conv_tails
            else:
                mixed, state_vk, conv_tail = layer.linear_attn.prefill(normed)
                if cot:
                    recurrent_states[idx] = state_vk
                    conv_tails[idx] = conv_tail
            hidden = hidden + mixed.float()
            mlp_in = _offset_rmsnorm(
                hidden,
                layer.post_attention_layernorm.weight,
                self.cfg.vlm_rms_norm_eps,
                out_dtype=compute_dtype,
                weight_compute=layer._post_norm_w_compute,
            )
            hidden = hidden + layer.mlp(mlp_in).float()

        if not cot:
            return None, recurrent_states, conv_tails
        first_token = self._predict_next_token_tensor(hidden[-1:])
        return first_token, recurrent_states, conv_tails

    def _decode_layers_eager(
        self,
        step_h: torch.Tensor,
        s_cos: torch.Tensor,
        s_sin: torch.Tensor,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
        recurrent_states: list[torch.Tensor | None],
        conv_tails: list[torch.Tensor | None],
        *,
        slot_buf: torch.Tensor | None = None,
        slot: int | None = None,
        attn_mask: torch.Tensor | None = None,
        gdn_out_buf: torch.Tensor | None = None,
        ssm_idx_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        compute_dtype = self.layers[0].mlp.gate_proj.weight.dtype
        prefix_map = {idx: s for s, idx in enumerate(self.cfg.prefix_layer_indices)}
        for idx, layer in enumerate(self.layers):
            normed = _offset_rmsnorm(
                step_h,
                layer.input_layernorm.weight,
                self.cfg.vlm_rms_norm_eps,
                out_dtype=compute_dtype,
                weight_compute=layer._in_norm_w_compute,
            )
            if layer.layer_type == "full_attention":
                kv_slot = prefix_map[idx]
                if slot_buf is not None:
                    mixed = layer.self_attn.decode_step_static(
                        normed,
                        s_cos,
                        s_sin,
                        k_caches[kv_slot],
                        v_caches[kv_slot],
                        slot_buf,
                        attn_mask,
                    )
                else:
                    assert slot is not None
                    mixed = layer.self_attn.decode_step(
                        normed, s_cos, s_sin, k_caches[kv_slot], v_caches[kv_slot], slot
                    )
            else:
                state_vk = recurrent_states[idx]
                conv_tail = conv_tails[idx]
                assert state_vk is not None and conv_tail is not None
                mixed = layer.linear_attn.decode_step_inplace(
                    normed,
                    state_vk,
                    conv_tail,
                    out_buf=gdn_out_buf,
                    ssm_idx=ssm_idx_buf,
                )
            step_h = step_h + mixed.float()
            mlp_in = _offset_rmsnorm(
                step_h,
                layer.post_attention_layernorm.weight,
                self.cfg.vlm_rms_norm_eps,
                out_dtype=compute_dtype,
                weight_compute=layer._post_norm_w_compute,
            )
            step_h = step_h + layer.mlp(mlp_in).float()
        return step_h

    def decode_step_inplace(
        self,
        token_buf: torch.Tensor,
        slot_buf: torch.Tensor,
        mrope_pos_buf: torch.Tensor,
        attn_mask: torch.Tensor | None,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
        recurrent_states: list[torch.Tensor | None],
        conv_tails: list[torch.Tensor | None],
        *,
        gdn_out_buf: torch.Tensor | None = None,
        ssm_idx_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Graph-capturable single-token decode updating caches and recurrent states in place."""
        step_h = self.embed_tokens(token_buf).float()
        ang = mrope_pos_buf.float().unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        s_cos, s_sin = ang.cos(), ang.sin()
        if self.fused_decode:
            step_h = self._fused_decode_layers(
                step_h,
                s_cos,
                s_sin,
                slot_buf,
                k_caches,
                v_caches,
                recurrent_states,
                conv_tails,
            )
        else:
            step_h = self._decode_layers_eager(
                step_h,
                s_cos,
                s_sin,
                k_caches,
                v_caches,
                recurrent_states,
                conv_tails,
                slot_buf=slot_buf,
                attn_mask=attn_mask,
                gdn_out_buf=gdn_out_buf,
                ssm_idx_buf=ssm_idx_buf,
            )
        return self._predict_next_token_tensor(step_h)

    def prefill_and_decode(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        img_idx: torch.Tensor,
        vid_idx: torch.Tensor,
        image_embeds: torch.Tensor,
        video_embeds: torch.Tensor,
        *,
        cot: bool,
        max_cot_tokens: int,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
        prefill: Callable[..., Any] | None = None,
    ) -> list[int]:
        first_token, recurrent_states, conv_tails = (prefill or self.prefill_only)(
            input_ids,
            positions,
            img_idx,
            vid_idx,
            image_embeds,
            video_embeds,
            cot=cot,
            k_caches=k_caches,
            v_caches=v_caches,
        )
        if not cot or first_token is None:
            return []

        length = int(input_ids.shape[0])
        generated: list[int] = []
        token_id = int(first_token.item())
        slot = length
        mrope_pos = int(positions.max().item()) + 1
        limit = min(max_cot_tokens, _MAX_CONTEXT - length)
        device = input_ids.device

        for _ in range(limit):
            generated.append(token_id)
            tok_tensor = torch.tensor([token_id], dtype=torch.long, device=device)
            step_h = self.embed_tokens(tok_tensor).float()
            ang = torch.tensor(
                [[float(mrope_pos)]], device=device
            ) * self.inv_freq.unsqueeze(0)
            s_cos, s_sin = ang.cos(), ang.sin()
            if self.fused_decode:
                step_h = self._fused_decode_layers(
                    step_h,
                    s_cos,
                    s_sin,
                    torch.tensor([slot], dtype=torch.long, device=device),
                    k_caches,
                    v_caches,
                    recurrent_states,
                    conv_tails,
                )
            else:
                step_h = self._decode_layers_eager(
                    step_h,
                    s_cos,
                    s_sin,
                    k_caches,
                    v_caches,
                    recurrent_states,
                    conv_tails,
                    slot=slot,
                )
            slot += 1
            mrope_pos += 1
            if token_id == self.cfg.eos_token_id:
                break
            token_id = self._predict_next_token(step_h)
        return generated


# Per Euler step: attention and MLP modulation of every layer, then the final norm's.
StepModulations = list[tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]]


class _DM1ActionLayer(nn.Module):
    def __init__(
        self,
        cfg: DM1FlashArchConfig,
        *,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Any = None,
    ) -> None:
        super().__init__()
        rotary_dim = int(cfg.action_head_dim * cfg.action_partial_rotary_factor)
        self.input_layernorm = nn.Module()
        self.input_layernorm.weight = nn.Parameter(torch.empty(cfg.action_hidden_size))
        self.post_attention_layernorm = nn.Module()
        self.post_attention_layernorm.weight = nn.Parameter(
            torch.empty(cfg.action_hidden_size)
        )
        self.self_attn = _DM1FullAttention(
            cfg.action_hidden_size,
            cfg.action_num_attention_heads,
            cfg.action_num_key_value_heads,
            cfg.action_head_dim,
            cfg.action_rms_norm_eps,
            rotary_dim,
            tp_size=tp_size,
            tp_rank=tp_rank,
            tp_group=tp_group,
        )
        self.mlp = _SwiGLUMLP(
            cfg.action_hidden_size,
            cfg.action_intermediate_size,
            tp_size=tp_size,
            tp_group=tp_group,
        )


class DM1ActionExpert(nn.Module):
    """8-layer AdaRMSNorm conditional Flow Matching action expert."""

    def __init__(
        self,
        cfg: DM1FlashArchConfig,
        *,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Any = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        h = cfg.action_hidden_size
        self.layers = nn.ModuleList(
            [
                _DM1ActionLayer(
                    cfg, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group
                )
                for _ in range(cfg.action_num_layers)
            ]
        )
        self.input_time_modulators = nn.ModuleList(
            [nn.Linear(h, 3 * h, bias=True) for _ in range(cfg.action_num_layers)]
        )
        self.mlp_time_modulators = nn.ModuleList(
            [nn.Linear(h, 3 * h, bias=True) for _ in range(cfg.action_num_layers)]
        )
        self.final_time_modulator = nn.Linear(h, 3 * h, bias=True)
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.empty(h))

        self.init_buffers(self.final_time_modulator.weight.device)

    def init_buffers(self, device: torch.device) -> None:
        rotary_dim = int(
            self.cfg.action_head_dim * self.cfg.action_partial_rotary_factor
        )
        inv_freq = 1.0 / (
            self.cfg.action_rope_theta
            ** (
                torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device)
                / rotary_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer(
            "offsets",
            torch.arange(self.cfg.chunk_size, dtype=torch.long, device=device),
            persistent=False,
        )

    @staticmethod
    def _ada_norm(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        mod: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        h = hidden.shape[-1]
        norm = _offset_rmsnorm(hidden, weight, eps, out_dtype=torch.float32)
        scale = mod[:, :h]
        shift = mod[:, h : 2 * h]
        return (norm * (1.0 + scale) + shift).to(out_dtype)

    @staticmethod
    def _gate(mod: torch.Tensor, hidden_size: int) -> torch.Tensor:
        return mod[:, 2 * hidden_size : 3 * hidden_size]

    def denoise(
        self,
        noise: torch.Tensor,
        invalid_action: torch.Tensor,
        suffix_pos: torch.Tensor,
        prefix_ks: list[torch.Tensor],
        prefix_vs: list[torch.Tensor],
        attn_mask: torch.Tensor | None,
        action_in_proj: nn.Linear,
        action_out_proj: nn.Linear,
        step_mods: StepModulations,
    ) -> torch.Tensor:
        """Run Flow Matching Euler integration from t=1.0 down to 0."""
        num_steps = len(step_mods)
        h_size = self.cfg.action_hidden_size
        eps = self.cfg.action_rms_norm_eps
        compute_dtype = self.layers[0].mlp.gate_proj.weight.dtype
        angles = (suffix_pos + self.offsets).float().unsqueeze(
            -1
        ) * self.inv_freq.unsqueeze(0)
        cos = angles.cos()
        sin = angles.sin()

        x = noise.float().masked_fill(invalid_action, 0.0)
        dt = 1.0 / float(num_steps)
        for in_mods, mlp_mods, final_mod in step_mods:
            hidden = action_in_proj(x)
            for idx, layer in enumerate(self.layers):
                normed = self._ada_norm(
                    hidden,
                    layer.input_layernorm.weight,
                    in_mods[idx],
                    eps,
                    compute_dtype,
                )
                o = layer.self_attn.action_attend(
                    normed,
                    cos,
                    sin,
                    prefix_ks[idx],
                    prefix_vs[idx],
                    attn_mask=attn_mask,
                )
                hidden = hidden + o.float() * self._gate(in_mods[idx], h_size)
                mlp_in = self._ada_norm(
                    hidden,
                    layer.post_attention_layernorm.weight,
                    mlp_mods[idx],
                    eps,
                    compute_dtype,
                )
                down = layer.mlp(mlp_in)
                hidden = hidden + down.float() * self._gate(mlp_mods[idx], h_size)
            final_h = self._ada_norm(
                hidden, self.norm.weight, final_mod, eps, torch.float32
            )
            velocity = action_out_proj(final_h)
            x = (x - velocity * dt).masked_fill(invalid_action, 0.0)
        return x


class DM1FlashCoreModel(nn.Module):
    """Complete DM1-Flash neural network matching checkpoint tensor names 1-to-1."""

    def __init__(
        self,
        cfg: DM1FlashArchConfig,
        *,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Any = None,
    ) -> None:
        super().__init__()
        validate_arch_tp_size(cfg, tp_size)
        if not (0 <= tp_rank < tp_size):
            raise ValueError(f"DM1-Flash tp_rank={tp_rank} outside [0, {tp_size})")
        self.cfg = cfg
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.tp_group = tp_group
        self.local_vlm_kv_heads, _, _ = kv_shard_spec(
            cfg.vlm_num_key_value_heads, tp_size, tp_rank
        )
        self.local_vlm_linear_v_heads = cfg.vlm_linear_num_value_heads // tp_size
        self.local_vlm_linear_conv_dim = (
            2 * cfg.vlm_linear_num_key_heads * cfg.vlm_linear_key_head_dim
            + cfg.vlm_linear_num_value_heads * cfg.vlm_linear_value_head_dim
        ) // tp_size
        h = cfg.action_hidden_size
        self.visual = DM1VisionEncoder(
            cfg, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group
        )
        self.language_model = DM1VlmBackbone(
            cfg, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group
        )
        self.action_expert = DM1ActionExpert(
            cfg, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group
        )
        self.action_in_proj = nn.Linear(cfg.action_dim, h, bias=True)
        self.action_out_proj = nn.Linear(h, cfg.action_dim, bias=True)
        self.time_mlp_in = nn.Linear(h, h, bias=True)
        self.time_mlp_out = nn.Linear(h, h, bias=True)

        self.reset_buffers(self.action_in_proj.weight.device)

    def reset_buffers(self, device: torch.device) -> None:
        """Materialize all non-persistent rotary and time buffers on ``device``."""
        self.visual.init_buffers(device)
        self.language_model.init_buffers(device)
        self.action_expert.init_buffers(device)
        fractions = torch.linspace(
            0.0,
            1.0,
            self.cfg.action_hidden_size // 2,
            dtype=torch.float32,
            device=device,
        )
        periods = 0.004 * (4.0 / 0.004) ** fractions
        self.register_buffer("time_freq", (2.0 * math.pi) / periods, persistent=False)

    @torch.no_grad()
    def prepare_fast_weights(self) -> None:
        """Pack adjacent linear projections into zero-copy views for fused GEMMs."""
        for layer in self.language_model.layers:
            layer.pack_weights()
        for layer in self.action_expert.layers:
            layer.self_attn.pack_weights()
            layer.mlp.pack_weights()

    def precompute_step_modulations(self, num_steps: int) -> StepModulations:
        """Precompute FP32 per-step AdaRMSNorm modulations for num_steps Euler steps."""
        device = self.time_mlp_in.weight.device
        freq = self.time_freq.to(device)
        mods = []
        for step in range(num_steps):
            t_val = 1.0 - float(step) / float(num_steps)
            angle = torch.full((1, 1), t_val, dtype=torch.float32, device=device) * freq
            emb = torch.cat((angle.sin(), angle.cos()), dim=-1)
            cond = F.silu(self.time_mlp_out(F.silu(self.time_mlp_in(emb))))
            in_mods = [m(cond) for m in self.action_expert.input_time_modulators]
            mlp_mods = [m(cond) for m in self.action_expert.mlp_time_modulators]
            final_mod = self.action_expert.final_time_modulator(cond)
            mods.append((in_mods, mlp_mods, final_mod))
        return mods
