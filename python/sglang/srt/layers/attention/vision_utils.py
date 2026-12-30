"""Utility functions for vision attention layers."""

import functools
import itertools
from typing import Callable, NamedTuple, Sequence

import torch
import torch.nn.functional as F

from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_cpu

_is_cpu = is_cpu()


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


def _flash_can_batch(query: torch.Tensor) -> bool:
    """Whether PyTorch's flash forward may run segments of ``query`` as one batch.

    Only NVIDIA fp16/bf16 inputs that the flash forward serves, outside
    autograd, torch.compile and graph capture. The caller has already checked
    that cuDNN SDPA is off: cuDNN chooses its kernel per shape, and on Hopper a
    batch did not always match its segments bitwise.
    """
    return (
        torch.backends.cuda.flash_sdp_enabled()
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


def _segment_plan(
    segments: Sequence[tuple[int, int]], max_batched_len: int
) -> _SegmentPlan:
    singles, starts_by_len = [], {}
    for start, stop in segments:
        if start < stop <= start + max_batched_len:
            starts_by_len.setdefault(stop - start, []).append(start)
        elif start < stop:
            singles.append((start, stop))
    groups = []
    for length, starts in starts_by_len.items():
        # a batch's gathers and copies cost more than the one call two segments save
        if len(starts) < 3:
            singles.extend((start, start + length) for start in starts)
        else:
            groups.append((length, tuple(starts)))
    count = len(singles) + sum(len(starts) for _, starts in groups)
    return _SegmentPlan(tuple(singles), tuple(groups), count)


@functools.lru_cache(maxsize=256)
def _batch_plan(layout: tuple, max_batched_len: int, kind: str) -> _SegmentPlan | None:
    """The batched plan for ``layout``, or None when batching does not at least
    halve the attention calls: below that, a batch's gathers and copies cost
    more than the calls it saves. ``kind`` names the layout: segment
    ``"offsets"`` (cu_seqlens) or ``"lengths"``.
    """
    if kind == "lengths":
        layout = tuple(itertools.accumulate(layout, initial=0))
    plan = _segment_plan(tuple(zip(layout[:-1], layout[1:])), max_batched_len)
    if 2 * (len(plan.singles) + len(plan.groups)) <= plan.segments:
        return plan
    return None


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


def _plan_if_batched(query, layout, kind) -> _SegmentPlan | None:
    # cuDNN SDPA keeps one call per segment; read its flag once, before the layout.
    if torch.backends.cuda.cudnn_sdp_enabled():
        return None
    # Reject unprofitable layouts before querying the device.
    plan = _batch_plan(tuple(layout), _flash_key_block(query.shape[-1]), kind)
    if plan is not None and _flash_can_batch(query):
        return plan
    return None


def attend_packed_segments_batched(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bounds: tuple[int, ...],
    attend: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None],
) -> torch.Tensor | None:
    """Attention within each segment of packed ``[tokens, heads, head_dim]``
    inputs with equal short segments run as one batch, or None where that does
    not apply; the caller then keeps its own loop.

    ``bounds`` are the segment offsets on the host (``cu_seqlens``);
    ``attend(q, k, v, out)`` computes one batch of ``[n, length, heads, dim]``
    views into ``out``. Equal-length segments that fit in one flash key block
    run as one batch: the kernel cannot split their keys whatever the batch
    size, so each row keeps the arithmetic of its own call. Other segments get
    one call each, on the views the caller's loop takes. Batching needs cuDNN
    SDPA off and ``_flash_can_batch``, and must at least halve the calls. Pass an
    ``attend`` that always runs the flash forward, without dropout. Rows
    outside every segment are left unset.
    """
    if len(bounds) < 4:  # a batch needs three segments
        return None
    plan = _plan_if_batched(query, bounds, "offsets")
    return None if plan is None else _attend_plan(query, key, value, plan, attend)


def _on_nvidia(query: torch.Tensor) -> bool:
    return query.is_cuda and torch.version.hip is None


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
    on them. The result may be a non-contiguous ``[tokens, heads, head_dim]``
    view.
    """
    num_segments = len(lengths)
    if num_segments > 2 and not dropout_p:  # a batch needs three segments
        plan = _plan_if_batched(query, lengths, "lengths")
        if plan is not None:
            attend = functools.partial(_sdpa_into, scale=scale)
            return _attend_plan(query, key, value, plan, attend)
    # split_with_sizes, not split: the latter's Python wrapper costs host time
    q, k, v = (
        t.transpose(0, 1).unsqueeze(0).split_with_sizes(lengths, dim=2)
        for t in (query, key, value)
    )
    # Both loops make the same calls on the same views. Kimi-K3's joins the
    # outputs with one plain copy but runs two more host ops per segment;
    # SRT's joins them with a transposing copy and leaves the caller a second
    # one. On NVIDIA Kimi-K3's is faster for up to four segments, or when every
    # segment is long enough for the GPU, not the host, to set the pace: from
    # 512 tokens with 8 or more heads per rank, from 768 with fewer. Elsewhere
    # it was not measured, so SRT's loop stays.
    if _on_nvidia(query):
        long_segment = 512 if query.shape[1] >= 8 else 768
        if num_segments <= 4 or min(lengths) >= long_segment:
            outs = [
                F.scaled_dot_product_attention(
                    qi, ki, vi, dropout_p=dropout_p, scale=scale
                )
                .squeeze(0)
                .transpose(0, 1)
                for qi, ki, vi in zip(q, k, v)
            ]
            return outs[0] if len(outs) == 1 else torch.cat(outs)
    out = torch.cat(
        [
            F.scaled_dot_product_attention(
                qi, ki, vi, dropout_p=dropout_p, is_causal=False, scale=scale
            )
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


def update_vit_mlp_dummy_neurons_config(config):
    """CPU-only: pad the vision MLP hidden width to a multiple of tp_size.

    Some models (e.g. GLM4V) reuse `vision_config.out_hidden_size` as both the
    vision block MLP's hidden width and the vision->language projection width;
    only the former may be padded, so the padded value is stored under a
    separate `mlp_hidden_size` attribute instead of mutating `out_hidden_size`.
    The checkpoint's narrower gate_up_proj/down_proj weights are zero-padded
    automatically at load time by the generic CPU path in
    `sglang.srt.layers.linear` (gate_proj/up_proj are loaded as separate
    shards), so no custom weight-loading code is needed here.

    The per-rank shard width (padded size / tp_size) must also be a multiple
    of 32: it is used as the AMX GEMM's IC (down_proj input) and, doubled, as
    its OC (gate_up_proj's two concatenated per-rank outputs, so 32 keeps
    each individual chunk divisible by 16 too). Padding only to a multiple of
    tp_size (ignoring this) leaves the AMX weight-prepacking check failing
    silently, falling back to a slow non-AMX GEMM for every vision block.
    """
    AMX_TILE_ALIGN = 32
    mlp_hidden_size = config.vision_config.out_hidden_size
    if _is_cpu:
        from sglang.srt.layers.vocab_parallel_embedding import pad_vocab_size

        tp_size = get_parallel().tp_size
        mlp_hidden_size = pad_vocab_size(mlp_hidden_size, tp_size * AMX_TILE_ALIGN)
    setattr(config.vision_config, "mlp_hidden_size", mlp_hidden_size)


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
