"""PPLX protocol-v4 isolated prefill layout and attention.

One sequence is a context followed by question blocks. Context queries see the
whole sequence; question queries see the context and themselves. Recurrent and
convolution state branches from the context for every question.
"""

from __future__ import annotations

import msgspec
import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.pplx_shared_kv import (
    SharedKVPlan,
    build_shared_kv_plan,
    pplx_shared_kv_attention,
)
from sglang.kernels.ops.mamba.pplx_isolated_conv import pplx_isolated_conv


class IsolatedLayout(msgspec.Struct, frozen=True):
    positions: torch.Tensor
    prev: torch.Tensor
    state_idx: torch.Tensor
    block_idx: torch.Tensor
    block_unit: torch.Tensor
    cu_state: torch.Tensor
    cu_block: torch.Tensor
    shared_kv: SharedKVPlan


def _cumulative(values: list[int], device: torch.device | str) -> torch.Tensor:
    offsets = [0]
    for value in values:
        offsets.append(offsets[-1] + value)
    return torch.tensor(offsets, dtype=torch.int64, device=device)


def build_layout(
    input_ids: list[int],
    lengths: list[int],
    separator_id: int,
    marker_id: int,
    taps: int,
    device: torch.device | str,
) -> IsolatedLayout:
    """Build once per complete prefill, never once per model layer.

    Host lengths and IDs must describe complete, unpadded requests. Rejecting a
    missing marker is essential: continuing with causal history changes scores.
    """
    if taps < 1:
        raise ValueError("isolated prefill requires positive convolution taps")
    total_tokens = len(input_ids)
    if not lengths or any(n <= 0 for n in lengths) or sum(lengths) != total_tokens:
        raise ValueError("isolated prefill requires complete request lengths")

    positions = torch.empty(total_tokens, dtype=torch.int64)
    prev = torch.full((taps - 1, total_tokens), -1, dtype=torch.int64)
    state_ranges: list[torch.Tensor] = []
    block_ranges: list[torch.Tensor] = []
    units: list[int] = []
    state_lens: list[int] = []
    block_lens: list[int] = []

    offset = 0
    for unit, length in enumerate(lengths):
        ids = input_ids[offset : offset + length]
        if ids.count(separator_id) != 1 or ids[-1] != marker_id:
            raise ValueError("isolated prefill requires one separator and final marker")
        context = ids.index(separator_id) + 1
        ends: list[int] = []
        search_from = 0
        while search_from < length:
            idx = ids.index(marker_id, search_from)
            ends.append(idx + 1)
            search_from = idx + 1
        if not ends or ends[0] <= context:
            raise ValueError("readout markers must follow the context separator")

        state_lens.append(context)
        state_ranges.append(torch.arange(offset, offset + context, dtype=torch.int64))
        block_ranges.append(
            torch.arange(offset + context, offset + length, dtype=torch.int64)
        )
        positions[offset : offset + context] = torch.arange(context, dtype=torch.int64)
        for shift in range(1, taps):
            if context > shift:
                prev[shift - 1, offset + shift : offset + context] = torch.arange(
                    offset, offset + context - shift, dtype=torch.int64
                )

        begin = context
        for end in ends:
            size = end - begin
            units.append(unit)
            block_lens.append(size)
            positions[offset + begin : offset + end] = torch.arange(
                context, context + size, dtype=torch.int64
            )
            for shift in range(1, taps):
                # Question prefix tokens t < shift reach back into the context tail.
                t_start = max(0, shift - context)
                t_end = min(shift, size)
                if t_start < t_end:
                    prev[
                        shift - 1, offset + begin + t_start : offset + begin + t_end
                    ] = torch.arange(
                        offset + context + t_start - shift,
                        offset + context + t_end - shift,
                        dtype=torch.int64,
                    )
                if size > shift:
                    prev[shift - 1, offset + begin + shift : offset + end] = (
                        torch.arange(
                            offset + begin, offset + end - shift, dtype=torch.int64
                        )
                    )
            begin = end
        offset += length

    return IsolatedLayout(
        positions=positions.to(device),
        prev=prev.to(device),
        state_idx=torch.cat(state_ranges).to(device),
        block_idx=torch.cat(block_ranges).to(device),
        block_unit=torch.tensor(units, dtype=torch.int64, device=device),
        cu_state=_cumulative(state_lens, device),
        cu_block=_cumulative(block_lens, device),
        shared_kv=build_shared_kv_plan(
            context_lengths=state_lens,
            question_lengths=block_lens,
            owners=units,
            device=device,
        ),
    )


def full_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    layout: IsolatedLayout,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
) -> torch.Tensor:
    q = q.reshape(-1, num_heads, head_dim)
    k = k.reshape(-1, num_kv_heads, head_dim)
    v = v.reshape(-1, num_kv_heads, head_dim)
    value = pplx_shared_kv_attention(q, k, v, layout.shared_kv, layout.state_idx, scale)
    return value.reshape(-1, num_heads * head_dim)


def native_gated_rms_norm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    # Match Transformers Qwen3_5RMSNormGated rounding to input dtype before
    # weighting and gating; keeping FP32 intermediates shifts BF16 scores.
    value = x.float()
    value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)
    value = weight * value.to(x.dtype)
    return (value * F.silu(z.float())).to(x.dtype)


def gated_delta(
    module,
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    layout: IsolatedLayout,
) -> torch.Tensor:
    from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule

    query, key, value, z, b, a = module.fix_query_key_value_ordering(qkvz, ba)
    tokens = query.shape[0]
    mixed = torch.cat((query, key, value.reshape(tokens, -1)), dim=-1)
    if module.activation not in ("silu", "swish") or module.conv1d.bias is not None:
        raise ValueError("isolated GDN requires a bias-free SiLU convolution")
    mixed = pplx_isolated_conv(
        mixed.T.unsqueeze(0),
        module.conv1d.weight.squeeze(1),
        layout.prev,
        "silu",
    )[0].T
    kdim = module.key_dim // module.attn_tp_size
    vdim = module.value_dim // module.attn_tp_size
    query, key, value = mixed.split([kdim, kdim, vdim], dim=-1)
    q = query.reshape(1, tokens, -1, module.head_k_dim)
    k = key.reshape_as(q)
    v = value.reshape(1, tokens, -1, module.head_v_dim)
    beta = b.sigmoid().unsqueeze(0)
    g = (
        -module.A_log.float().exp() * F.softplus(a.float() + module.dt_bias)
    ).unsqueeze(0)
    # Contexts write unique slots; questions only read those shared slots.
    memory = torch.zeros(
        (len(layout.cu_state) - 1, v.shape[2], v.shape[3], q.shape[3]),
        dtype=torch.float32,
        device=q.device,
    )
    context_slots = torch.arange(memory.shape[0], device=q.device, dtype=torch.int64)
    core = torch.empty_like(v)
    for index, cu, slots, write in (
        (layout.state_idx, layout.cu_state, context_slots, True),
        (layout.block_idx, layout.cu_block, layout.block_unit, False),
    ):
        output, _, _ = chunk_gated_delta_rule(
            q[:, index],
            k[:, index],
            v[:, index],
            g[:, index],
            beta[:, index],
            initial_state=memory,
            initial_state_indices=slots,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True,
            inplace_update=write,
        )
        core[:, index] = output
    core = native_gated_rms_norm(
        core.reshape(-1, module.head_v_dim),
        z.reshape(-1, module.head_v_dim),
        module.norm.weight,
        module.norm.eps,
    )
    return module.out_proj(core.reshape(tokens, -1))[0]
