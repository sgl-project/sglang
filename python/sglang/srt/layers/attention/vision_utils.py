"""Utility functions for vision attention layers."""

import functools
import itertools
from typing import Callable, NamedTuple, Sequence

import torch
import torch.nn.functional as F

from sglang.srt.runtime_context import get_parallel


def _flash_key_block(head_dim: int) -> int:
    # Keys per block in PyTorch's flash forward, the unit it splits keys in.
    return 256 if head_dim <= 64 else 128 if head_dim <= 128 else 64


@functools.lru_cache(maxsize=None)
def _flash_serves(device_index: int, head_dim: int) -> bool:
    # PyTorch's flash forward: SM 8.0 and newer, head dim up to 256.
    return (
        torch.backends.cuda.is_flash_attention_available()
        and torch.cuda.get_device_capability(device_index) >= (8, 0)
        and head_dim <= 256
        and head_dim % 8 == 0
    )


def can_batch_packed_segments(query: torch.Tensor) -> bool:
    """Whether attend_packed_segments may batch segments of ``query``.

    Only NVIDIA fp16/bf16 inputs that PyTorch's flash forward serves, outside
    autograd, torch.compile and graph capture, and only while cuDNN SDPA is
    off: cuDNN chooses its kernel per shape, and on Hopper a batch did not
    always match its segments bitwise. Other kernels keep one call per segment.
    """
    return (
        not torch.backends.cuda.cudnn_sdp_enabled()
        and torch.backends.cuda.flash_sdp_enabled()
        and query.is_cuda
        and torch.version.hip is None
        and query.dtype in (torch.float16, torch.bfloat16)
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and not torch.cuda.is_current_stream_capturing()
        and _flash_serves(query.device.index, query.shape[-1])
    )


class _SegmentPlan(NamedTuple):
    singles: tuple[tuple[int, int], ...]
    # (length, segment starts) of equal short segments that run as one batch
    groups: tuple[tuple[int, tuple[int, ...]], ...]
    segments: int  # non-empty segments, i.e. calls without batching


@functools.lru_cache(maxsize=256)
def _segment_plan(
    layout: tuple[int, ...], max_batched_len: int, *, from_lengths: bool = False
) -> _SegmentPlan:
    bounds = tuple(itertools.accumulate(layout, initial=0)) if from_lengths else layout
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
        else:
            groups.append((length, tuple(starts)))
    segments = len(singles) + sum(len(starts) for _, starts in groups)
    return _SegmentPlan(tuple(singles), tuple(groups), segments)


@functools.lru_cache(maxsize=64)
def _group_index(length: int, starts: tuple[int, ...], device: torch.device):
    index = torch.tensor(starts)[:, None] + torch.arange(length)
    return index.flatten().to(device)


def release_packed_segment_indices() -> None:
    """Drop the cached device gather indices, e.g. before the GPU is released."""
    _group_index.cache_clear()


def _attend_plan(query, key, value, plan: _SegmentPlan, attend) -> torch.Tensor:
    out = query.new_empty(*query.shape[:-1], value.shape[-1])
    for start, stop in plan.singles:
        attend(
            *(t[start:stop].unsqueeze(0) for t in (query, key, value)),
            out[start:stop].unsqueeze(0),
        )
    for length, starts in plan.groups:
        index = _group_index(length, starts, query.device)
        count = len(starts)
        batch_out = out.new_empty(count, length, *out.shape[1:])
        attend(
            *(t[index].unflatten(0, (count, length)) for t in (query, key, value)),
            batch_out,
        )
        out.index_copy_(0, index, batch_out.flatten(0, 1))
    return out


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
    max_batched_len = 0
    if batch and can_batch_packed_segments(query):
        max_batched_len = _flash_key_block(query.shape[-1])
    plan = _segment_plan(tuple(bounds), max_batched_len)
    return _attend_plan(query, key, value, plan, attend)


def sdpa_packed_segments(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    lengths: Sequence[int],
    *,
    scale: float | None = None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """``F.scaled_dot_product_attention`` within each segment of packed
    ``[tokens, heads, head_dim]`` inputs. ``lengths`` are the segment lengths
    on the host and add up to the token count.

    Every call that runs alone sees its segment with the strides of
    ``t[start:stop].transpose(0, 1).unsqueeze(0)``: cuDNN's result can depend
    on them. Without batching, this runs the loop SRT or Kimi-K3 had. The
    result may be a non-contiguous ``[tokens, heads, head_dim]`` view.
    """
    num_segments = len(lengths)
    if num_segments != 1 and not dropout_p and can_batch_packed_segments(query):
        plan = _segment_plan(
            tuple(lengths), _flash_key_block(query.shape[-1]), from_lengths=True
        )
        # batch only when that at least halves the attention calls: a batch
        # adds gathers and copies that a few saved calls do not pay for
        if 2 * (len(plan.singles) + len(plan.groups)) <= plan.segments:
            return _attend_plan(
                query, key, value, plan, functools.partial(_sdpa_into, scale=scale)
            )
    # split_with_sizes, not split: the latter's Python wrapper costs host time
    q, k, v = (
        t.transpose(0, 1).unsqueeze(0).split_with_sizes(lengths, dim=2)
        for t in (query, key, value)
    )
    # Both loops make the same calls on the same views. Kimi-K3's joins the
    # outputs with one plain copy but runs two more host ops per segment;
    # SRT's joins them with a transposing copy and leaves the caller a second
    # one. On H200 Kimi-K3's is faster for up to four segments, or when every
    # segment is long enough for the GPU, not the host, to set the pace: from
    # 512 tokens with 8 or more heads per rank, from 768 with fewer.
    long_segment = 512 if query.shape[1] >= 8 else 768
    if num_segments <= 4 or min(lengths) >= long_segment:
        outs = [
            F.scaled_dot_product_attention(qi, ki, vi, dropout_p=dropout_p, scale=scale)
            .squeeze(0)
            .transpose(0, 1)
            for qi, ki, vi in zip(q, k, v)
        ]
        return outs[0] if len(outs) == 1 else torch.cat(outs)
    out = torch.cat(
        [
            F.scaled_dot_product_attention(qi, ki, vi, dropout_p=dropout_p, scale=scale)
            for qi, ki, vi in zip(q, k, v)
        ],
        dim=2,
    )
    return out[0].transpose(0, 1)


def _sdpa_into(q, k, v, out, *, scale):
    if q.shape[0] == 1:
        q, k, v = (t[0].transpose(0, 1).unsqueeze(0) for t in (q, k, v))
    else:
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    out.copy_(F.scaled_dot_product_attention(q, k, v, scale=scale).transpose(1, 2))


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
