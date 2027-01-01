"""DeepSeek-V4.1 vision tower and aligner."""

from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

from sglang.srt.layers.attention.vision import (
    VisionAttention,
    VisionAttentionMetadata,
    prepare_vision_attention_metadata,
)


class _FP32RMSNorm(nn.Module):
    """Fused FP32 RMSNorm for bf16/fp16 vision activations with FP32 weights."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = dim
        self.variance_epsilon = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        return F.rms_norm(
            x.to(torch.float32),
            (self.hidden_size,),
            self.weight,
            self.variance_epsilon,
        ).to(orig_dtype)


def _rms_norm(dim: int) -> nn.Module:
    # Vision norm weights stay FP32 while activations run in bf16/fp16.
    return _FP32RMSNorm(dim, eps=1e-6)


@lru_cache(8)
def get_vision_cos_sin(n_h: int, n_w: int, dim: int, theta: float):
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
    freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    freqs = freqs.flatten(1)
    return freqs.cos().unsqueeze(1).contiguous(), freqs.sin().unsqueeze(1).contiguous()


@lru_cache(32)
def _get_vision_cos_sin_on_device(
    n_h: int,
    n_w: int,
    dim: int,
    theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = get_vision_cos_sin(n_h, n_w, dim, theta)
    return cos.to(device).contiguous(), sin.to(device).contiguous()


if _HAS_TRITON:

    @triton.jit
    def _vision_qk_rotary_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        total_rows,
        n_heads,
        half_dim: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row_offs = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        d_offs = tl.arange(0, BLOCK_D)
        mask = (row_offs[:, None] < total_rows) & (d_offs[None, :] < half_dim)
        token_idx = row_offs // n_heads
        cs_offs = token_idx[:, None] * half_dim + d_offs[None, :]
        cos_val = tl.load(cos_ptr + cs_offs, mask=mask, other=0.0).to(tl.float32)
        sin_val = tl.load(sin_ptr + cs_offs, mask=mask, other=0.0).to(tl.float32)

        head_dim = half_dim * 2
        first_offs = row_offs[:, None] * head_dim + d_offs[None, :]
        second_offs = first_offs + half_dim

        q1 = tl.load(q_ptr + first_offs, mask=mask, other=0.0).to(tl.float32)
        q2 = tl.load(q_ptr + second_offs, mask=mask, other=0.0).to(tl.float32)
        qo1 = (q1 * cos_val - q2 * sin_val).to(q_out_ptr.dtype.element_ty)
        qo2 = (q2 * cos_val + q1 * sin_val).to(q_out_ptr.dtype.element_ty)
        tl.store(q_out_ptr + first_offs, qo1, mask=mask)
        tl.store(q_out_ptr + second_offs, qo2, mask=mask)

        k1 = tl.load(k_ptr + first_offs, mask=mask, other=0.0).to(tl.float32)
        k2 = tl.load(k_ptr + second_offs, mask=mask, other=0.0).to(tl.float32)
        ko1 = (k1 * cos_val - k2 * sin_val).to(k_out_ptr.dtype.element_ty)
        ko2 = (k2 * cos_val + k1 * sin_val).to(k_out_ptr.dtype.element_ty)
        tl.store(k_out_ptr + first_offs, ko1, mask=mask)
        tl.store(k_out_ptr + second_offs, ko2, mask=mask)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    dtype = x.dtype
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dtype)


class PatchEmbed(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.proj = nn.Linear(3 * args.vision_patch_size**2, args.vision_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.flatten(1))


def apply_vision_rotary(q, k, position_embeddings, x_shape):
    # The reference pairs the two halves of each head, with FP32 arithmetic.
    cos, sin = position_embeddings
    if (
        _HAS_TRITON
        and q.is_cuda
        and k.is_cuda
        and q.ndim == 3
        and q.shape == k.shape
        and q.shape[-1] % 2 == 0
        and q.shape[-1] <= 512
    ):
        num_tokens, n_heads, head_dim = q.shape
        half_dim = head_dim // 2
        total_rows = num_tokens * n_heads
        if total_rows == 0:
            return q.clone(), k.clone()
        q_contig = q if q.is_contiguous() else q.contiguous()
        k_contig = k if k.is_contiguous() else k.contiguous()
        cos_contig = cos if cos.is_contiguous() else cos.contiguous()
        sin_contig = sin if sin.is_contiguous() else sin.contiguous()
        q_out = torch.empty_like(q_contig)
        k_out = torch.empty_like(k_contig)
        block_rows = 4
        block_d = max(16, triton.next_power_of_2(half_dim))
        grid = (triton.cdiv(total_rows, block_rows),)
        _vision_qk_rotary_kernel[grid](
            q_contig,
            k_contig,
            cos_contig,
            sin_contig,
            q_out,
            k_out,
            total_rows,
            n_heads,
            half_dim=half_dim,
            BLOCK_ROWS=block_rows,
            BLOCK_D=block_d,
        )
        return q_out, k_out
    return apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)


class Attention(VisionAttention):
    def __init__(self, args):
        super().__init__(
            embed_dim=args.vision_dim,
            num_heads=args.vision_n_heads,
            projection_size=args.vision_dim,
            use_qkv_parallel=True,
            use_data_parallel=True,
            customized_position_embedding_applier=apply_vision_rotary,
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        metadata: VisionAttentionMetadata,
    ) -> torch.Tensor:
        return (
            super()
            .forward(
                x,
                position_embeddings=(cos, sin),
                forward_metadata=metadata,
            )
            .squeeze(0)
        )


class MLP(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.w1 = nn.Linear(args.vision_dim, 2 * args.vision_inter_dim, bias=False)
        self.w2 = nn.Linear(args.vision_inter_dim, args.vision_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.norm1 = _rms_norm(args.vision_dim)
        self.attn = Attention(args)
        self.norm2 = _rms_norm(args.vision_dim)
        self.mlp = MLP(args)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        metadata: VisionAttentionMetadata,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, metadata)
        return x + self.mlp(self.norm2(x))


class ViT(nn.Module):
    """DeepSeek ViT: full bidirectional attention over one image with 2D RoPE."""

    def __init__(self, args):
        super().__init__()
        self.rope_dim = args.vision_dim // args.vision_n_heads // 2
        self.rope_theta = args.vision_rope_theta
        self.patch_embed = PatchEmbed(args)
        self.blocks = nn.ModuleList([Block(args) for _ in range(args.vision_n_layers)])
        self.norm = _rms_norm(args.vision_dim)

    def forward(self, patches: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        x = self.patch_embed(patches)
        cos, sin = _get_vision_cos_sin_on_device(
            n_h, n_w, self.rope_dim, self.rope_theta, x.device
        )
        # Passing the known length avoids device-to-host length discovery per layer.
        metadata = prepare_vision_attention_metadata(
            torch.tensor([0, x.shape[0]], dtype=torch.int32),
            x.device,
            max_seqlen=x.shape[0],
        )
        for block in self.blocks:
            x = block(x, cos, sin, metadata)
        return self.norm(x)


class Aligner(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.downsample_ratio = args.vision_downsample_ratio
        in_dim = args.vision_dim * self.downsample_ratio**2
        self.w1 = nn.Linear(in_dim, args.dim)
        self.w2 = nn.Linear(args.dim, args.dim)

    def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        r = self.downsample_ratio
        x = x.view(n_h, n_w, -1).permute(2, 0, 1)
        x = F.pad(x, (0, -n_w % r, 0, -n_h % r))
        x = F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)
        return self.w2(F.gelu(self.w1(x)))
