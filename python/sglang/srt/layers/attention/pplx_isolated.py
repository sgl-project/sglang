"""PPLX protocol-v4 isolated prefill layout and attention.

One sequence is a report followed by question blocks. Report queries see the
whole sequence; question queries see the report and themselves. Recurrent and
convolution state branches from the report for every question.
"""

from dataclasses import dataclass

import torch


@dataclass
class IsolatedLayout:
    positions: torch.Tensor
    prev: torch.Tensor
    state_idx: torch.Tensor
    block_idx: torch.Tensor
    block_unit: torch.Tensor
    cu_state: torch.Tensor
    cu_block: torch.Tensor
    kidx: torch.Tensor
    cu_q: torch.Tensor
    cu_k: torch.Tensor
    max_q: int
    max_k: int


def build_layout(input_ids, lengths, separator_id, marker_id, taps, device):
    """Build once per complete prefill, never once per model layer.

    Host lengths and IDs must describe complete, unpadded requests. Rejecting a
    missing marker is essential: continuing with causal history changes scores.
    """
    if not lengths or any(n <= 0 for n in lengths) or sum(lengths) != len(input_ids):
        raise ValueError("isolated prefill requires complete request lengths")
    positions, states, blocks, units, keys = [], [], [], [], []
    state_lens, block_lens, q_lens, k_lens = [], [], [], []
    previous = [[-1] * len(input_ids) for _ in range(taps - 1)]
    offset = 0
    for unit, length in enumerate(lengths):
        ids = input_ids[offset : offset + length]
        if ids.count(separator_id) != 1 or ids[-1] != marker_id:
            raise ValueError("isolated prefill requires one separator and final marker")
        context = ids.index(separator_id) + 1
        ends = [i + 1 for i, token in enumerate(ids) if token == marker_id]
        if not ends or ends[0] <= context:
            raise ValueError("readout markers must follow the context separator")
        state_lens.append(context)
        states.extend(range(offset, offset + context))
        q_lens.append(context)
        k_lens.append(length)
        keys.extend(range(offset, offset + length))
        positions.extend(range(context))
        for t in range(context):
            for shift in range(1, taps):
                if t >= shift:
                    previous[shift - 1][offset + t] = offset + t - shift
        begin = context
        for end in ends:
            size = end - begin
            blocks.extend(range(offset + begin, offset + end))
            units.append(unit)
            block_lens.append(size)
            q_lens.append(size)
            k_lens.append(context + size)
            keys.extend(range(offset, offset + context))
            keys.extend(range(offset + begin, offset + end))
            positions.extend(range(context, context + size))
            for t in range(size):
                for shift in range(1, taps):
                    source = begin + t - shift if t >= shift else context + t - shift
                    if source >= 0:
                        previous[shift - 1][offset + begin + t] = offset + source
            begin = end
        offset += length

    def tensor(values):
        return torch.tensor(values, dtype=torch.int64, device=device)

    def cumulative(values, dtype=torch.int64):
        offsets = [0]
        for value in values:
            offsets.append(offsets[-1] + value)
        return torch.tensor(offsets, dtype=dtype, device=device)

    return IsolatedLayout(
        tensor(positions),
        tensor(previous).reshape(taps - 1, len(input_ids)),
        tensor(states),
        tensor(blocks),
        tensor(units),
        cumulative(state_lens),
        cumulative(block_lens),
        tensor(keys),
        cumulative(q_lens, torch.int32),
        cumulative(k_lens, torch.int32),
        max(q_lens),
        max(k_lens),
    )


def full_attention(q, k, v, layout, num_heads, num_kv_heads, head_dim, scale):
    from torch.nn.attention.varlen import varlen_attn

    q = q.reshape(-1, num_heads, head_dim)
    k = k.reshape(-1, num_kv_heads, head_dim)
    v = v.reshape(-1, num_kv_heads, head_dim)
    value = varlen_attn(
        q,
        k[layout.kidx],
        v[layout.kidx],
        layout.cu_q,
        layout.cu_k,
        layout.max_q,
        layout.max_k,
        scale=scale,
        window_size=(-1, -1),
        enable_gqa=num_heads != num_kv_heads,
    )
    return value.reshape(-1, num_heads * head_dim)


def gated_delta(module, qkvz, ba, layout):
    from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
    from sglang.kernels.ops.pplx_isolated_conv import isolated_conv

    query, key, value, z, b, a = module.fix_query_key_value_ordering(qkvz, ba)
    tokens = query.shape[0]
    mixed = torch.cat((query, key, value.reshape(tokens, -1)), dim=-1)
    if module.activation not in ("silu", "swish") or module.conv1d.bias is not None:
        raise ValueError("isolated GDN requires a bias-free SiLU convolution")
    mixed = isolated_conv(
        mixed.T.unsqueeze(0), module.conv1d.weight.squeeze(1), layout.prev, "silu"
    )[0].T
    kdim = module.key_dim // module.attn_tp_size
    vdim = module.value_dim // module.attn_tp_size
    query, key, value = mixed.split([kdim, kdim, vdim], dim=-1)
    q = query.reshape(1, tokens, -1, module.head_k_dim)
    k = key.reshape_as(q)
    v = value.reshape(1, tokens, -1, module.head_v_dim)
    beta = b.sigmoid().unsqueeze(0)
    g = (
        -module.A_log.float().exp()
        * torch.nn.functional.softplus(a.float() + module.dt_bias)
    ).unsqueeze(0)
    # The SGLang chunk kernel supports grouped Q/K heads and indexed state pools.
    # Contexts write unique slots; questions ONLY READ those shared slots.
    memory = torch.zeros(
        (len(layout.cu_state) - 1, v.shape[2], v.shape[3], q.shape[3]),
        dtype=torch.float32,
        device=q.device,
    )
    context_slots = torch.arange(memory.shape[0], device=q.device, dtype=torch.int64)
    outputs = []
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
        outputs.append((index, output))
    core = torch.empty_like(v)
    for index, output in outputs:
        core[:, index] = output
    core = module.norm(
        core.reshape(-1, module.head_v_dim), z.reshape(-1, module.head_v_dim)
    )
    return module.out_proj(core.reshape(tokens, -1))[0]
