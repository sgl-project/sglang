"""ROCm: Inkling2 decoder layers apply their input norms inside the block attention
residual kernel instead of after it."""

import torch

from sglang.kernels.ops.layernorm.inkling2_norm_hip import attn_res
from sglang.srt.models.inkling_common.inkling2_attn import AttentionSources


def _norm(norm):
    return (norm.weight, norm.pre_weight, norm.eps, norm.output_dtype)


def _normed_attn_res(state, blocks, partial, queries, scaled, norms, out=None):
    """block_attn_res with one RMSNorm per query applied in the same kernel; out
    receives the normalized (queries, tokens, hidden)."""
    if queries.ndim == 1:
        queries = queries.unsqueeze(0)
    addend = None
    if isinstance(partial, tuple):
        partial, addend = partial
    sources = [*blocks, partial]
    return attn_res(
        sources,
        addend,
        scaled.view(queries.shape)
        if scaled is not None
        else queries.float() * (sources[0].shape[-1] ** -0.5),
        normalize_values=state.attn_res.normalize_values,
        norms=norms,
        out=out,
    )


def _attention_inputs(layer, state, norms, out=None):
    if state.blocks:
        queries = state.attn_res.attn_query(layer.layer_id)
        scaled = state.attn_res.scaled_query("attn", layer.layer_id)
    else:
        # A single source takes all the weight, whatever the query.
        queries = scaled = state.partial.new_zeros(
            (len(norms), state.partial.shape[-1]), dtype=torch.float32
        )
    return _normed_attn_res(
        state, state.blocks, state.partial, queries, scaled, norms, out
    )


def attention_input(layer, state):
    """The layer's attention input: the block attention residual with attn_norm (local
    layers) or the q / k / v input norms (global layers) applied in the same kernel."""
    if layer.is_local:
        return _attention_inputs(layer, state, [_norm(layer.attn_norm)])[0]
    partial = state.partial
    stacked = partial.new_empty(
        (3, *partial.shape), dtype=layer.q_input_norm.output_dtype
    )
    q, k, v = _attention_inputs(
        layer,
        state,
        [
            _norm(norm)
            for norm in (layer.q_input_norm, layer.k_input_norm, layer.v_input_norm)
        ],
        stacked,
    )
    return AttentionSources(q, k, v)


def mlp_input(layer, state, attention):
    """The layer's MLP input, with mlp_norm applied in the residual kernel."""
    res, idx = state.attn_res, layer.layer_id
    if res.is_block_boundary(idx):
        blocks, partial = [*state.blocks, state.partial], attention
    else:
        blocks, partial = state.blocks, (state.partial, attention)
    return _normed_attn_res(
        state,
        blocks,
        partial,
        res.mlp_queries[idx],
        res.scaled_query("mlp", idx),
        [_norm(layer.mlp_norm)],
    )[0]


def _sp_sources(state, sp):
    return [sp.block(block) for block in state.blocks], sp.block(state.partial)


def sp_attention_input(layer, state, sp):
    """Prefill SP (inkling2_sp_hip): attention_input of this rank's block rows, all-gathered (in FP8) to the
    step's rows."""
    blocks, partial = _sp_sources(state, sp)
    norms = (
        [_norm(layer.attn_norm)]
        if layer.is_local
        else [
            _norm(norm)
            for norm in (layer.q_input_norm, layer.k_input_norm, layer.v_input_norm)
        ]
    )
    out = partial.new_empty((len(norms), *partial.shape), dtype=norms[0][3])
    if blocks:
        queries = state.attn_res.attn_query(layer.layer_id)
        scaled = state.attn_res.scaled_query("attn", layer.layer_id)
    else:
        queries = scaled = partial.new_zeros(
            (len(norms), partial.shape[-1]), dtype=torch.float32
        )
    _normed_attn_res(state, blocks, partial, queries, scaled, norms, out)
    full = sp.gather_attention_input(out)
    return full[0] if layer.is_local else AttentionSources(*full.unbind(0))


def sp_moe(layer, state, attention, sp):
    """Prefill SP with AITER experts: route and MX-quantize the MoE input of this rank's block rows, gather the
    packed rows (quantized input, scales, top-k weights and ids; exact), run this rank's experts on every row and
    reduce-scatter their partial sums to this rank's window. attention is the window of the attention
    convolution's output."""
    from sglang.srt.models.inkling_common import inkling2_moe_aiter

    res, idx = state.attn_res, layer.layer_id
    blocks, partial = _sp_sources(state, sp)
    attention = sp.block(attention)
    if res.is_block_boundary(idx):
        blocks, partial = [*blocks, partial], attention
    else:
        partial = (partial, attention)
    normed = _normed_attn_res(
        state,
        blocks,
        partial,
        res.mlp_queries[idx],
        res.scaled_query("mlp", idx),
        [_norm(layer.mlp_norm)],
    )[0]
    experts = layer.mlp.experts
    # Under --enable-eplb every rank counts the real rows of its block (Inkling2Gate.forward).
    weights, ids = layer.mlp.gate(
        normed, sp_tokens=sp.tokens, sp_first_row=sp.offset + sp.block_start
    )
    q, scale = inkling2_moe_aiter.quantize_input(experts, normed)
    q, scale, weights, ids = sp.gather_rows(q, scale, weights.float(), ids.int())
    sums = inkling2_moe_aiter.forward(
        experts, None, weights, ids, True, quantized=(q, scale), reduce=False
    )
    return sp.reduce_scatter(sums)
