"""Utility functions for vision attention layers."""

import functools
from typing import Callable

import torch
import torch.nn.functional as F

from sglang.srt.runtime_context import get_parallel


def _flash_key_block(head_dim: int) -> int:
    # Keys per block in PyTorch's flash forward, the unit it splits keys in.
    return 256 if head_dim <= 64 else 128 if head_dim <= 128 else 64


def can_batch_packed_segments(query: torch.Tensor) -> bool:
    """Whether attend_packed_segments may batch segments of ``query``.

    Only NVIDIA fp16/bf16 inputs outside autograd, torch.compile and graph
    capture, and only while cuDNN SDPA is off: cuDNN chooses its kernel per
    shape, and on Hopper a batch did not always match its segments bitwise.
    """
    return (
        not torch.backends.cuda.cudnn_sdp_enabled()
        and query.is_cuda
        and torch.version.hip is None
        and query.dtype in (torch.float16, torch.bfloat16)
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and not torch.cuda.is_current_stream_capturing()
    )


@functools.lru_cache(maxsize=64)
def _packed_segment_plan(
    bounds: tuple[int, ...], max_batched_len: int, device: torch.device
) -> tuple[tuple, tuple]:
    singles, starts_by_len = [], {}
    for start, stop in zip(bounds[:-1], bounds[1:]):
        if start < stop <= start + max_batched_len:
            starts_by_len.setdefault(stop - start, []).append(start)
        elif start < stop:
            singles.append((start, stop))
    groups = []
    for length, starts in starts_by_len.items():
        if len(starts) == 1:
            singles.append((starts[0], starts[0] + length))
            continue
        index = torch.tensor(starts)[:, None] + torch.arange(length)
        groups.append((length, len(starts), index.flatten().to(device)))
    return tuple(singles), tuple(groups)


def attend_packed_segments(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bounds: tuple[int, ...],
    attend: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None],
    *,
    batch: bool = True,
) -> torch.Tensor:
    """Attention within each segment of packed ``[tokens, heads, head_dim]`` inputs.

    ``bounds`` are the segment offsets on the host (``cu_seqlens``);
    ``attend(q, k, v, out)`` computes one batch of ``[n, length, heads, dim]``
    views into ``out``. Equal-length segments that fit in one flash key block
    run as one batch: the kernel cannot split their keys whatever the batch
    size, so each row keeps the arithmetic of its own call. Inputs outside
    ``can_batch_packed_segments`` run one call per segment. Pass
    ``batch=False`` when ``attend`` may pick another kernel or a batch would
    change the result, e.g. with dropout. Rows outside every segment are left
    unset.
    """
    out = query.new_empty(*query.shape[:-1], value.shape[-1])
    max_batched_len = 0
    if batch and can_batch_packed_segments(query):
        max_batched_len = _flash_key_block(query.shape[-1])
    singles, groups = _packed_segment_plan(tuple(bounds), max_batched_len, query.device)
    for start, stop in singles:
        attend(
            *(t[start:stop].unsqueeze(0) for t in (query, key, value)),
            out[start:stop].unsqueeze(0),
        )
    for length, count, index in groups:
        batch_out = out.new_empty(count, length, *out.shape[1:])
        attend(
            *(t[index].unflatten(0, (count, length)) for t in (query, key, value)),
            batch_out,
        )
        out.index_copy_(0, index, batch_out.flatten(0, 1))
    return out


def sdpa_packed_segments(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bounds: tuple[int, ...],
    *,
    scale: float | None = None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """``F.scaled_dot_product_attention`` within each segment of packed
    ``[tokens, heads, head_dim]`` inputs. ``bounds`` are host offsets from 0
    to the token count.

    Every call that runs alone sees its segment with the strides of
    ``t[start:stop].transpose(0, 1).unsqueeze(0)``: cuDNN's result can depend
    on them. Without batching, this runs the loop SRT or Kimi-K3 had.
    """
    if not dropout_p and can_batch_packed_segments(query):
        singles, groups = _packed_segment_plan(
            tuple(bounds), _flash_key_block(query.shape[-1]), query.device
        )
        # batch only when that at least halves the attention calls: a batch
        # adds gathers and copies that a few saved calls do not pay for
        if len(singles) + 2 * len(groups) <= sum(n for _, n, _ in groups):

            def attend(q, k, v, out):
                if q.shape[0] == 1:
                    q, k, v = (t[0].transpose(0, 1).unsqueeze(0) for t in (q, k, v))
                else:
                    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
                out.copy_(
                    F.scaled_dot_product_attention(q, k, v, scale=scale).transpose(1, 2)
                )

            return attend_packed_segments(query, key, value, bounds, attend)
    lengths = [stop - start for start, stop in zip(bounds[:-1], bounds[1:])]
    # Kimi-K3's loop slices each segment, which costs host time per segment,
    # and joins the outputs with one plain copy: flash and cuDNN lay them out
    # as [1, s, h, d]. SRT's loop splits views once and joins with two
    # transposing copies. On H200 Kimi-K3's is faster for up to two segments
    # or segments of 640 tokens or more, SRT's for more and shorter ones.
    if len(lengths) <= 2 or min(lengths) >= 640:
        return torch.cat(
            [
                F.scaled_dot_product_attention(
                    query[start:stop].transpose(0, 1).unsqueeze(0),
                    key[start:stop].transpose(0, 1).unsqueeze(0),
                    value[start:stop].transpose(0, 1).unsqueeze(0),
                    dropout_p=dropout_p,
                    scale=scale,
                )
                .squeeze(0)
                .transpose(0, 1)
                for start, stop in zip(bounds[:-1], bounds[1:])
            ]
        )
    q, k, v = (
        t.transpose(0, 1).unsqueeze(0).split(lengths, dim=2)
        for t in (query, key, value)
    )
    out = torch.cat(
        [
            F.scaled_dot_product_attention(qi, ki, vi, dropout_p=dropout_p, scale=scale)
            for qi, ki, vi in zip(q, k, v)
        ],
        dim=2,
    )
    return out[0].transpose(0, 1).contiguous()


def update_vit_attn_dummy_heads_config(config):
    """Update HF config to ensure vision attention num_attention_heads is divisible by tp_size"""
    tp_size = get_parallel().attn_tp_size
    num_heads = getattr(
        config.vision_config,
        "num_heads",
        getattr(config.vision_config, "num_attention_heads", None),
    )
    head_dim = config.vision_config.hidden_size // num_heads
    num_dummy_heads = 0

    if num_heads % tp_size != 0:
        num_dummy_heads = ((num_heads + tp_size - 1) // tp_size) * tp_size - num_heads

    setattr(config.vision_config, "head_dim", head_dim)
    setattr(config.vision_config, "num_dummy_heads", num_dummy_heads)


def pad_vit_attn_dummy_heads(config, name: str, loaded_weight: torch.Tensor):
    """Pad attention qkv weights for dummy heads"""
    num_dummy_heads = config.vision_config.num_dummy_heads
    if num_dummy_heads == 0:
        return loaded_weight
    head_dim = config.vision_config.head_dim

    if "attn.qkv_proj" in name:
        wq, wk, wv = loaded_weight.chunk(3, dim=0)
        if name.endswith(".weight"):
            dummy_shape = [num_dummy_heads, head_dim, wq.shape[-1]]
        elif name.endswith(".bias"):
            dummy_shape = [num_dummy_heads, head_dim]
        else:
            raise RuntimeError(f"Unsupported weight with name={name}")
        pad_func = lambda x: torch.cat(
            [x.unflatten(0, (-1, head_dim)), x.new_zeros(dummy_shape)], dim=0
        ).flatten(0, 1)
        wq, wk, wv = pad_func(wq), pad_func(wk), pad_func(wv)
        loaded_weight = torch.cat([wq, wk, wv], dim=0)
    elif any([_ in name for _ in ["attn.q_proj", "attn.k_proj", "attn.v_proj"]]):
        if name.endswith(".weight"):
            dummy_shape = [num_dummy_heads, head_dim, loaded_weight.shape[-1]]
        elif name.endswith(".bias"):
            dummy_shape = [num_dummy_heads, head_dim]
        else:
            raise RuntimeError(f"Unsupported weight with name={name}")
        padded_weight = loaded_weight.new_zeros(dummy_shape)
        loaded_weight = torch.cat(
            [loaded_weight.unflatten(0, (-1, head_dim)), padded_weight], dim=0
        ).flatten(0, 1)
    elif "attn.proj.weight" in name:
        padded_weight = loaded_weight.new_zeros(
            loaded_weight.shape[0], head_dim * num_dummy_heads
        )
        loaded_weight = torch.cat([loaded_weight, padded_weight], dim=-1)
    elif "attn.q_norm.weight" in name or "attn.k_norm.weight" in name:
        if loaded_weight.numel() == head_dim:
            return loaded_weight
        padded_weight = loaded_weight.new_zeros(head_dim * num_dummy_heads)
        loaded_weight = torch.cat([loaded_weight, padded_weight], dim=0)
    return loaded_weight
