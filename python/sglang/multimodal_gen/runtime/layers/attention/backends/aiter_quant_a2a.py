"""Ulysses exchange of quantized Q/K/V for the aiter_quant mxfp6 attention backend.

AITER's intranode attention all-to-all quantizes each role while pushing it into
the peers' receive buffers, so the exchange moves MXFP6 Q/K and per-channel FP8 V
instead of BF16. The receive buffers are MHA v4's packed operands, so attention
runs on them without a quantization pass of its own.
"""

import functools
from types import SimpleNamespace

import torch

from sglang.multimodal_gen.runtime.distributed import get_sp_group
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_ulysses_parallel_rank,
    get_ulysses_parallel_world_size,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.aiter_quant import (
    AITERQuantImpl,
)

_HEAD_DIM = 128
# Measured on Wan2.2 A14B at Ulysses 8 (MI355X): 512 push blocks beat the default 128 by 1%.
_BLOCKS = 512
# The op's handshake buffers are cached per shape; the opposite parity holds the
# previous trio, so each shape needs one op only.
_OPS: dict[tuple[tuple[int, ...], float], object] = {}


def _load_api() -> SimpleNamespace | None:
    try:
        from aiter import dtypes
        from aiter.ops.flydsl.attention_a2a_intranode import AttentionA2AIntraNodeOp
        from aiter.ops.mha_v4 import (
            AttentionFormat,
            AttentionScaleMode,
            mha_v4_packed,
            mxfp6_k_view,
            native_fp8_format,
        )
    except ImportError:
        return None
    return SimpleNamespace(
        op_cls=AttentionA2AIntraNodeOp,
        fp8=dtypes.fp8,
        mxfp6=AttentionFormat.MXFP6,
        v_format=native_fp8_format(),
        block_scale=AttentionScaleMode.E8M0_PER_1X32,
        channel_scale=AttentionScaleMode.F32_PER_CHANNEL,
        mha_v4_packed=mha_v4_packed,
        mxfp6_k_view=mxfp6_k_view,
    )


_API = _load_api()


@functools.cache
def _is_gfx950() -> bool:
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    return arch.split(":")[0] == "gfx950"


def is_quantized_exchange_backend(impl: object) -> bool:
    """Whether this attention implementation can take the quantized exchange."""
    return (
        _API is not None and isinstance(impl, AITERQuantImpl) and impl.format == "mxfp6"
    )


def can_exchange_quantized(impl: object, query: torch.Tensor) -> bool:
    """Whether ``exchange_attend_quantized`` serves this self-attention call.

    ``query`` is the [B, S_local, H, 128] sequence shard of one role.
    """
    world_size = get_ulysses_parallel_world_size()
    return (
        is_quantized_exchange_backend(impl)
        and world_size in (2, 4, 8)
        and query.dim() == 4
        and query.shape[-1] == _HEAD_DIM
        and query.shape[2] % world_size == 0
        and query.dtype == torch.bfloat16
        and query.is_cuda
        and _is_gfx950()
    )


def _op(shape: tuple[int, ...], softmax_scale: float):
    op = _OPS.get((shape, softmax_scale))
    if op is None:
        op = _OPS[(shape, softmax_scale)] = _API.op_cls(
            rank=get_ulysses_parallel_rank(),
            world_size=get_ulysses_parallel_world_size(),
            shape=shape,
            quant=("mxfp6", "e4m3_pc"),
            block_num=_BLOCKS,
            return_packed=True,
            softmax_scale=softmax_scale,
            inbox_memory="finegrained",
            group=get_sp_group().ulysses_group,
        )
    return op


def _attend_one(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    softmax_scale: float,
    out: torch.Tensor,
) -> None:
    # [1, S_local, H, 128] BF16 per role in; [1, S, H_local, 128] BF16 into out.
    op = _op(tuple(query.shape), softmax_scale)
    stream = torch.cuda.current_stream()
    q, k, v = (
        op.submit_role(role, x.contiguous(), stream=stream)
        for role, x in enumerate((query, key, value))
    )
    world_size = get_ulysses_parallel_world_size()
    _, seq_local, heads, dim = query.shape
    seq, heads_local = seq_local * world_size, heads // world_size
    q_payload = q.payload.view(1, seq, heads_local, dim // 32 * 24)
    q_scale = q.scale.view(1, seq, heads_local, dim // 32)
    k_payload, k_scale = _API.mxfp6_k_view(k.payload, k.scale, 1, seq, heads_local)
    v_payload = v.payload.view(1, seq, heads_local, dim).view(_API.fp8)
    v_scale = v.scale.view(1, heads_local, dim)
    _API.mha_v4_packed(
        q_payload,
        k_payload,
        v_payload,
        q_scale,
        k_scale,
        v_scale,
        _API.mxfp6,
        _API.mxfp6,
        _API.v_format,
        _API.block_scale,
        _API.block_scale,
        _API.channel_scale,
        softmax_scale=softmax_scale,
        out=out,
    )


def exchange_attend_quantized(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Ulysses input exchange plus attention: [B, S_local, H, 128] BF16 per role in,
    [B, S, H_local, 128] BF16 out. Callers check ``can_exchange_quantized`` first."""
    world_size = get_ulysses_parallel_world_size()
    batch, seq_local, heads, dim = query.shape
    out = query.new_empty(batch, seq_local * world_size, heads // world_size, dim)
    for b in range(batch):
        _attend_one(
            query[b : b + 1],
            key[b : b + 1],
            value[b : b + 1],
            softmax_scale,
            out[b : b + 1],
        )
    return out
