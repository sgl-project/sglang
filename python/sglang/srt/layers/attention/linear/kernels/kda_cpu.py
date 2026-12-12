"""Native CPU implementations of the KDA (Kimi Delta Attention) kernels.

KDA carries a per-channel decay gate, so neither the Triton kernels (no CPU
driver) nor the packed CPU gated-delta-rule kernels (per-head scalar gate) can
run it. These functions evaluate the same recurrence token by token in float32,
which is the reference the chunked kernels approximate, and keep the signatures
of the Triton entry points they replace in kda_triton.
"""

from typing import Optional

import torch

L2NORM_EPS = 1e-6


def kda_gate(
    gate_raw: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: Optional[torch.Tensor],
    lower_bound: Optional[float],
    softplus_beta: float,
    softplus_threshold: float,
) -> torch.Tensor:
    """Per-channel log decay for a [tokens, heads, head_k_dim] raw gate."""
    activations = gate_raw if dt_bias is None else gate_raw + dt_bias
    decay = A_log.exp().reshape(1, -1, 1)
    if lower_bound is not None:
        return lower_bound * torch.sigmoid(decay * activations)
    else:
        pass
    scaled = softplus_beta * activations
    softplus = torch.where(
        scaled <= softplus_threshold,
        torch.log1p(scaled.exp()) / softplus_beta,
        activations,
    )
    return -decay * softplus


def kda_recurrence(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    use_qk_l2norm: bool,
) -> torch.Tensor:
    """Run the delta rule over each sequence and commit its recurrent state.

    Args:
        q: Queries as [tokens, num_k_heads, head_k_dim].
        k: Keys shaped like q.
        v: Values as [tokens, num_v_heads, head_v_dim].
        log_decay: Per-channel log decay as [tokens, num_v_heads, head_k_dim].
        beta: Delta-rule step size as [tokens, num_v_heads].
        initial_state: Pool of [num_v_heads, head_v_dim, head_k_dim] states.
        initial_state_indices: One pool slot per sequence; a negative slot
            starts from zero and is not written back.

    Returns:
        Outputs as [tokens, num_v_heads, head_v_dim]; padding tokens stay zero.
    """
    num_tokens, num_v_heads, head_v_dim = v.shape
    head_k_dim = k.shape[-1]
    group_size = num_v_heads // k.shape[1]
    outputs = torch.zeros_like(v)
    boundaries = cu_seqlens.tolist()
    slots = initial_state_indices.tolist()

    for sequence, slot in enumerate(slots):
        begin, end = boundaries[sequence], boundaries[sequence + 1]
        if end <= begin:
            continue
        else:
            pass
        # Hoisted out of the token loop: every elementwise term is independent
        # across tokens, so only the four state updates stay sequential.
        queries = q[begin:end].float()
        keys = k[begin:end].float()
        if use_qk_l2norm:
            queries = (
                queries * queries.pow(2).sum(-1, keepdim=True).add(L2NORM_EPS).rsqrt()
            )
            keys = keys * keys.pow(2).sum(-1, keepdim=True).add(L2NORM_EPS).rsqrt()
        else:
            pass
        queries = queries.mul(scale)
        if group_size > 1:
            # One key head per value head needs no expansion, and
            # repeat_interleave would copy both tensors to say so.
            queries = queries.repeat_interleave(group_size, dim=1)
            keys = keys.repeat_interleave(group_size, dim=1)
        else:
            pass
        # The token loop indexes the head axis against a [heads, 1, dim] state,
        # so carry that axis here rather than unsqueezing once per token.
        queries = queries.unsqueeze(2)
        keys = keys.unsqueeze(2)
        values = v[begin:end].float()
        decays = log_decay[begin:end].float().exp().unsqueeze(2)
        step_sizes = beta[begin:end].float().unsqueeze(-1).unsqueeze(-1)

        if slot >= 0:
            state = initial_state[slot].float()
        else:
            state = queries.new_zeros((num_v_heads, head_v_dim, head_k_dim))

        for token in range(end - begin):
            key = keys[token]
            state = state * decays[token]
            value = values[token] - state.mul(key).sum(-1)
            state = state + value.unsqueeze(-1).mul(step_sizes[token]) * key
            outputs[begin + token] = state.mul(queries[token]).sum(-1)

        if slot >= 0:
            initial_state[slot] = state.to(initial_state.dtype)
        else:
            pass
    return outputs


def chunk_kda_cpu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    initial_state_indices: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    lower_bound: Optional[float] = None,
    output_intermediate_states: bool = False,
    track_state: Optional[torch.Tensor] = None,
    track_chunk_idx: Optional[torch.Tensor] = None,
    beta_is_raw: bool = False,
    chunk_indices: Optional[torch.Tensor] = None,
    chunk_offsets: Optional[torch.Tensor] = None,
    **kwargs,
) -> torch.Tensor:
    """CPU stand-in for the chunked KDA prefill kernel."""
    if output_intermediate_states or track_state is not None:
        raise NotImplementedError(
            "The CPU KDA prefill kernel does not materialize per-chunk states; "
            "serve with --mamba-radix-cache-strategy no_buffer"
        )
    else:
        pass
    if cu_seqlens is None:
        raise NotImplementedError("The CPU KDA prefill kernel needs cu_seqlens")
    else:
        pass
    num_v_heads, head_k_dim = v.shape[-2], k.shape[-1]
    tokens = v.shape[-3]
    log_decay = g.reshape(tokens, num_v_heads, head_k_dim)
    if A_log is not None:
        log_decay = kda_gate(
            log_decay.float(),
            A_log.reshape(-1),
            None if dt_bias is None else dt_bias.reshape(num_v_heads, head_k_dim),
            lower_bound,
            1.0,
            20.0,
        )
    else:
        pass
    step_sizes = beta.reshape(tokens, num_v_heads).float()
    outputs = kda_recurrence(
        q=q.reshape(tokens, -1, head_k_dim),
        k=k.reshape(tokens, -1, head_k_dim),
        v=v.reshape(tokens, num_v_heads, -1),
        log_decay=log_decay,
        beta=step_sizes.sigmoid() if beta_is_raw else step_sizes,
        scale=k.shape[-1] ** -0.5 if scale is None else scale,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
    )
    return outputs.reshape(v.shape).to(v.dtype)


def fused_sigmoid_gating_delta_rule_update_kda_cpu(
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    softplus_beta: float,
    softplus_threshold: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    scale: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    is_kda: bool = False,
    lower_bound: Optional[float] = None,
    disable_state_update: bool = False,
    intermediate_states_buffer: Optional[torch.Tensor] = None,
    **kwargs,
) -> torch.Tensor:
    """CPU stand-in for the fused KDA recurrent decode kernel."""
    if not is_kda:
        raise NotImplementedError(
            "This CPU kernel serves the KDA per-channel gate; the scalar gate "
            "has its own packed CPU kernel"
        )
    else:
        pass
    if disable_state_update or intermediate_states_buffer is not None:
        raise NotImplementedError(
            "The CPU KDA kernel does not support speculative target verify"
        )
    else:
        pass
    if cu_seqlens is None:
        raise NotImplementedError("The CPU KDA decode kernel needs cu_seqlens")
    else:
        pass
    num_v_heads, head_k_dim = v.shape[-2], k.shape[-1]
    tokens = v.shape[-3]
    outputs = kda_recurrence(
        q=q.reshape(tokens, -1, head_k_dim),
        k=k.reshape(tokens, -1, head_k_dim),
        v=v.reshape(tokens, num_v_heads, -1),
        log_decay=kda_gate(
            a.reshape(tokens, num_v_heads, head_k_dim).float(),
            A_log.reshape(-1),
            dt_bias.reshape(num_v_heads, head_k_dim),
            lower_bound,
            softplus_beta,
            softplus_threshold,
        ),
        beta=b.reshape(tokens, num_v_heads).float().sigmoid(),
        scale=k.shape[-1] ** -0.5 if scale is None else scale,
        initial_state=initial_state_source,
        initial_state_indices=initial_state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
    )
    return outputs.reshape(v.shape).to(v.dtype)
