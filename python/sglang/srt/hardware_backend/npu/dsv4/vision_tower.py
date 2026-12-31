# SPDX-License-Identifier: Apache-2.0
"""Ascend execution for the V4.1 vision tower. Keep the checkpoint module layout."""

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention import vision as vision_attention
from sglang.srt.layers.linear import QKVParallelLinear, RowParallelLinear
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models.deepseek_v41_vit import (
    Aligner,
    ViT,
    get_vision_cos_sin,
)

# A single Q/K rotation saves launches until FP32 scratch copies dominate.
_MAX_STACKED_ROPE_PATCHES = 3072


def _has_forward_hooks(module):
    return bool(module._forward_hooks or module._forward_pre_hooks)


def _is_replicated_linear(layer):
    """Only bypass TP dispatch for ordinary, unhooked local projections."""
    return (
        type(layer) in (QKVParallelLinear, RowParallelLinear)
        and layer.parallel_group == "replicated"
        and type(layer.quant_method) is UnquantizedLinearMethod
        and not layer.skip_bias_add
        and not _has_forward_hooks(layer)
    )


def _attend(attn, q, k, v, ends):
    scale = attn.softmax_scale
    options = {
        "actual_seq_lengths": ends,
        "actual_seq_lengths_kv": ends,
        "scale": scale if scale is not None else q.shape[-1] ** -0.5,
        "num_heads": q.shape[1],
        "num_key_value_heads": k.shape[1],
        "sparse_mode": 0,
        "input_layout": "TND",
    }

    context, _ = vision_attention.fused_infer_attention_score(q, k, v, **options)
    return context.flatten(1)


def _rotary_tables(cos, sin):
    # RotaryMul pairs the two halves of each head. Broadcast over Q/K and heads.
    return cos.repeat(1, 1, 2).unsqueeze(0), sin.repeat(1, 1, 2).unsqueeze(0)


def _split_rotary(qkv, heads, cos, sin):
    """Split a replicated projection into contiguous TND tensors for FIA."""
    tokens = qkv.shape[0]
    qkv = qkv.view(tokens, 3, heads, -1)
    rotate = torch.ops.npu.npu_rotary_mul
    if tokens <= _MAX_STACKED_ROPE_PATCHES:
        # One transpose replaces three slice copies and the Q/K stack.
        packed = qkv.transpose(0, 1).contiguous()
        q, k = rotate(packed[:2].float(), cos, sin).to(qkv.dtype).unbind(0)
        return q, k, packed[2]

    # Bound FP32 scratch space on large images.
    def apply(x):
        return rotate(x.float().unsqueeze(0), cos, sin).squeeze(0).to(x.dtype)

    q, k, v = (x.contiguous() for x in qkv.unbind(1))
    return apply(q), apply(k), v


def _has_local_attention_projections(attn):
    return _is_replicated_linear(attn.qkv_proj) and _is_replicated_linear(attn.proj)


def _can_inline_block(block):
    """Keep the original module calls and input ranks for hooks and custom projections."""
    attn = block.attn
    return (
        not _has_forward_hooks(block)
        and not _has_forward_hooks(attn)
        and _has_local_attention_projections(attn)
    )


class AscendViT(ViT):
    """Encode independent grids with per-image rotary coordinates and attention."""

    def __init__(self, args):
        super().__init__(args)
        self.uses_ascend_attention = (
            bool(self.blocks) and self.blocks[0].attn.qkv_backend_name == "ascend_attn"
        )

        self._use_rotary_mul = (
            self.uses_ascend_attention and not self.blocks[0].attn._rl_on_policy_target
        )

    def forward(self, patches: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        length = n_h * n_w
        if patches.shape[0] != length:
            raise ValueError("Image patch count does not match its ViT grid")
        x = self.patch_embed(patches)
        cos, sin = get_vision_cos_sin(n_h, n_w, self.rope_dim, self.rope_theta)
        cos, sin = cos.to(x.device), sin.to(x.device)
        # FIA consumes host sequence ends. Reuse one list for all blocks.
        ends = [length]
        metadata = vision_attention.prepare_vision_attention_metadata(
            torch.tensor([0, length], dtype=torch.int32, device="cpu"),
            "cpu" if self.uses_ascend_attention else x.device,
            max_seqlen=length,
            actual_seq_lengths_cpu=ends,
        )
        if (
            self._use_rotary_mul
            and not torch.is_grad_enabled()
            and all(map(_can_inline_block, self.blocks))
        ):
            cos, sin = _rotary_tables(cos, sin)
            for block in self.blocks:
                attn = block.attn
                qkv = F.linear(block.norm1(x), attn.qkv_proj.weight, attn.qkv_proj.bias)
                q, k, v = _split_rotary(
                    qkv, attn.num_attention_heads_per_partition, cos, sin
                )
                context = _attend(attn, q, k, v, ends)
                x = x + F.linear(context, attn.proj.weight, attn.proj.bias)
                x = x + block.mlp(block.norm2(x))
            return self.norm(x)

        for block in self.blocks:
            x = block(x, cos, sin, metadata)
        return self.norm(x)


def _merge_vision_patches(x: torch.Tensor, h: int, w: int, r: int) -> torch.Tensor:
    """Group non-overlapping windows in the checkpoint's (channel, dy, dx) order."""
    channels = x.shape[-1]
    grid = x.view(h, w, channels)
    if h % r or w % r:
        grid = F.pad(grid, (0, 0, 0, -w % r, 0, -h % r))
    windows = grid.view(grid.shape[0] // r, r, grid.shape[1] // r, r, channels)
    # Match unfold(...).T strides too. A contiguous input selects a different
    # BF16 projection kernel on 910C and changes the resulting image embeddings.
    return windows.permute(4, 1, 3, 0, 2).reshape(channels * r * r, -1).T


class AscendAligner(Aligner):
    def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        x = _merge_vision_patches(x, n_h, n_w, self.downsample_ratio)
        return self.w2(F.gelu(self.w1(x)))
