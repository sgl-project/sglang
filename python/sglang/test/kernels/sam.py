"""PyTorch references for the SAM relative-position bias, attention and window kernels."""

import torch
import torch.nn.functional as F


def sam_rel_pos_bias_reference(
    rel_h: torch.Tensor, rel_w: torch.Tensor
) -> torch.Tensor:
    batch, heads, queries, key_height, _ = rel_h.shape
    key_width = rel_w.shape[-1]
    return (rel_h + rel_w).view(batch, heads, queries, key_height * key_width)


def sam_rel_pos_attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_h: torch.Tensor,
    rel_w: torch.Tensor,
    dtype: torch.dtype = torch.float32,
    query_chunk: int = 1024,
) -> torch.Tensor:
    """SDPA in ``dtype`` with the materialized bias, one query chunk at a time.

    The bias is summed in the input dtype, as in the model; a dense fp32 bias for
    16384 tokens would take 12 GiB.
    """
    out = torch.empty(q.shape, dtype=dtype, device=q.device)
    k, v = k.to(dtype), v.to(dtype)
    for s in range(0, q.shape[2], query_chunk):
        e = s + query_chunk
        bias = sam_rel_pos_bias_reference(rel_h[:, :, s:e], rel_w[:, :, s:e])
        out[:, :, s:e] = F.scaled_dot_product_attention(
            q[:, :, s:e].to(dtype), k, v, attn_mask=bias.to(dtype)
        )
    return out


def make_windows(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """[B, H, W, C] -> zero-padded [B * num_windows, ws, ws, C] windows."""
    batch, height, width, channels = x.shape
    pad_h = (window_size - height % window_size) % window_size
    pad_w = (window_size - width % window_size) % window_size
    padded = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    return (
        padded.view(
            batch,
            (height + pad_h) // window_size,
            window_size,
            (width + pad_w) // window_size,
            window_size,
            channels,
        )
        .permute(0, 1, 3, 2, 4, 5)
        .contiguous()
        .view(-1, window_size, window_size, channels)
    )


def window_unpartition_add_reference(
    windows: torch.Tensor,
    shortcut: torch.Tensor,
    window_size: int,
) -> torch.Tensor:
    batch, height, width, _ = shortcut.shape
    padded_height = (height + window_size - 1) // window_size * window_size
    padded_width = (width + window_size - 1) // window_size * window_size
    restored = windows.view(
        batch,
        padded_height // window_size,
        padded_width // window_size,
        window_size,
        window_size,
        -1,
    )
    restored = restored.permute(0, 1, 3, 2, 4, 5).contiguous()
    restored = restored.view(batch, padded_height, padded_width, -1)
    return shortcut + restored[:, :height, :width, :].contiguous()
