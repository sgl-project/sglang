from typing import Optional

import torch


# mamba
def causal_conv1d_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias_: Optional[torch.Tensor],
    conv_states: Optional[torch.Tensor],
    query_start_loc: Optional[torch.Tensor],
    cache_indices: Optional[torch.Tensor],
    has_initial_state: Optional[torch.Tensor],
    silu_activation: bool,
    pad_slot_id: int,
):
    # Reject before launch: cache_indices selects the conv-state row each
    # request reads/writes, and the kernel indexes it unchecked. Negative
    # ids are the documented padding sentinel (skipped by the kernel), but
    # an id past the pool writes into adjacent memory (#64150).
    if conv_states is not None and cache_indices is not None:
        num_slots = conv_states.shape[0]
        if cache_indices.numel() and (cache_indices >= num_slots).any().item():
            raise ValueError(
                f"cache_indices must be within [-1, {num_slots}) for "
                f"conv_states with {num_slots} slots, got "
                f"max={cache_indices.max().item()}"
            )
    torch.ops.sgl_kernel.causal_conv1d_fwd(
        x,
        weight,
        bias_,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        silu_activation,
        pad_slot_id,
    )


def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias_: Optional[torch.Tensor],
    silu_activation: bool,
    cache_seqlens: Optional[torch.Tensor],
    conv_state_indices: Optional[torch.Tensor],
    pad_slot_id: int,
):
    # Reject before launch: conv_state_indices selects the conv-state row to
    # update, and the kernel indexes it unchecked. Negative ids mark slots
    # with no state write (skipped by the kernel), but an id past the pool
    # writes into adjacent memory (#64150).
    if conv_state is not None and conv_state_indices is not None:
        num_slots = conv_state.shape[0]
        if conv_state_indices.numel() and (conv_state_indices >= num_slots).any().item():
            raise ValueError(
                f"conv_state_indices must be within [-1, {num_slots}) for "
                f"conv_state with {num_slots} slots, got "
                f"max={conv_state_indices.max().item()}"
            )
    torch.ops.sgl_kernel.causal_conv1d_update(
        x,
        conv_state,
        weight,
        bias_,
        silu_activation,
        cache_seqlens,
        conv_state_indices,
        pad_slot_id,
    )


def causal_conv1d_fn_cpu(
    mixed_qkv_transposed,
    conv_weights,
    bias,
    activation,
    conv_states,
    has_initial_state,
    cache_indices,
    query_start_loc,
    seq_lens_cpu,
    output_split_size=0,
    block_table=None,
):
    assert output_split_size == 0, (
        "causal_conv1d_fn_cpu does not support output_split_size"
    )
    return torch.ops.sgl_kernel.causal_conv1d_fwd_cpu(
        mixed_qkv_transposed,
        conv_weights,
        bias,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        activation == "silu",
        -1,
        True,
    )


def causal_conv1d_update_cpu(
    mixed_qkv,
    conv_states,
    conv_weights,
    bias,
    activation,
    conv_state_indices,
    intermediate_conv_window=None,
    intermediate_state_indices=None,
    retrieve_next_token=None,
    retrieve_next_sibling=None,
    retrieve_parent_token=None,
    pad_slot_id=-1,
):
    silu_activation = (
        activation if isinstance(activation, bool) else activation in ("silu", "swish")
    )
    return torch.ops.sgl_kernel.causal_conv1d_update_cpu(
        mixed_qkv.contiguous(),
        conv_states,
        conv_weights,
        bias,
        silu_activation,
        None,
        conv_state_indices,
        pad_slot_id,
        True,
        intermediate_conv_window,
        intermediate_state_indices,
        retrieve_next_token,
        retrieve_next_sibling,
        retrieve_parent_token,
    )


def chunk_gated_delta_rule_cpu(
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    cu_seqlens,
    head_first,
    use_qk_l2norm_in_kernel,
    initial_state_indices,
    eps=1e-6,
    out=None,
    A_log=None,
    dt_bias=None,
    beta_is_raw=False,
):
    core_attn_out = torch.ops.sgl_kernel.chunk_gated_delta_rule_cpu(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        True,  # output_final_state
        cu_seqlens,
        head_first,
        use_qk_l2norm_in_kernel,
        initial_state_indices,
        eps,
        out,
        A_log,
        dt_bias,
        beta_is_raw,
    )
    last_recurrent_state = initial_state
    h = None  # Todo: add return h support
    return core_attn_out, last_recurrent_state, h


def _mamba_chunk_scan_cpu_varlen(
    x,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    z,
    dt_bias,
    initial_states,
    cu_seqlens,
    dt_softplus,
    dt_limit,
    out,
    return_final_states,
    return_intermediate_states,
    state_dtype,
    return_track_states,
    track_seq_idx,
    track_end_locs,
):
    """Packed varlen scan: a single kernel launch for all sequences.

    Intermediate (global chunk-grid) and track states are extracted inside the
    same launch from the materialized per-chunk states, instead of re-running
    the scan on every prefix.
    """
    import sgl_kernel  # noqa: F401

    batch, total_tokens, nheads, headdim = x.shape
    dstate = B.shape[-1]
    result_dtype = state_dtype or C.dtype
    cu = cu_seqlens.to(device="cpu", dtype=torch.int64)
    num_seqs = cu.numel() - 1

    # Requested (seq, global position) pairs: chunk-grid boundaries first, then tracks.
    req_seq = []
    req_pos = []
    num_global_chunks = 0
    if (return_intermediate_states or return_track_states) and num_seqs > 0:
        num_global_chunks = (total_tokens + chunk_size - 1) // chunk_size
        boundaries = torch.arange(num_global_chunks, dtype=torch.int64) * chunk_size
        # last sequence whose start <= boundary (skips empty sequences)
        owner = torch.searchsorted(cu[:-1].contiguous(), boundaries, right=True) - 1
        req_seq.append(owner.clamp_(0, num_seqs - 1))
        req_pos.append(boundaries)
    num_track = 0
    if (
        return_track_states
        and track_seq_idx is not None
        and track_end_locs is not None
        and track_end_locs.numel() > 0
    ):
        num_track = track_end_locs.numel()
        req_seq.append(track_seq_idx.to(device="cpu", dtype=torch.int64).reshape(-1))
        req_pos.append(track_end_locs.to(device="cpu", dtype=torch.int64).reshape(-1))

    state_seq_idx = torch.cat(req_seq) if req_seq else None
    state_pos = torch.cat(req_pos) if req_pos else None

    output, varlen_states, req_states = (
        torch.ops.sgl_kernel.mamba_chunk_scan_combined_varlen_cpu(
            x,
            dt,
            A,
            B,
            C,
            chunk_size,
            D,
            z,
            dt_bias,
            initial_states,
            cu,
            state_seq_idx,
            state_pos,
            dt_softplus,
            dt_limit[0],
            dt_limit[1],
            result_dtype,
            out,
        )
    )
    if out is not None and output.data_ptr() != out.data_ptr():
        out.copy_(output)

    if num_seqs > 0:
        final_states = varlen_states[-1:]
    else:
        final_states = torch.zeros(
            batch, nheads, headdim, dstate, dtype=result_dtype, device=x.device
        )

    if return_intermediate_states or return_track_states:
        intermediate_states = req_states[:num_global_chunks].unsqueeze(0)
    else:
        intermediate_states = None

    if return_track_states:
        if num_track > 0:
            track_states = req_states[num_global_chunks:]
        else:
            track_states = req_states.new_empty((0, nheads, headdim, dstate))
        return intermediate_states, varlen_states, track_states

    if return_intermediate_states:
        if return_final_states:
            return intermediate_states, final_states, varlen_states
        return intermediate_states, varlen_states
    if return_final_states:
        return final_states, varlen_states
    return varlen_states


def mamba_chunk_scan_combined(
    x,
    dt,
    A,
    B,
    C,
    chunk_size,
    D=None,
    z=None,
    dt_bias=None,
    initial_states=None,
    seq_idx=None,
    chunk_indices=None,
    chunk_offsets=None,
    cu_seqlens=None,
    dt_softplus=False,
    dt_limit=(0.0, float("inf")),
    out=None,
    return_final_states=False,
    return_varlen_states=False,
    return_intermediate_states=False,
    state_dtype=None,
    return_track_states=False,
    track_seq_idx=None,
    track_end_locs=None,
):
    if x.device.type != "cpu":
        raise ValueError("sgl_kernel.mamba.mamba_chunk_scan_combined only supports CPU")

    use_native = x.dtype in (torch.bfloat16, torch.float16)
    if return_varlen_states:
        assert cu_seqlens is not None, (
            "cu_seqlens must be provided if return_varlen_states is True"
        )
    if use_native and return_varlen_states:
        assert x.shape[0] == 1, "CPU varlen Mamba scan requires batch=1"
        return _mamba_chunk_scan_cpu_varlen(
            x,
            dt,
            A,
            B,
            C,
            chunk_size,
            D,
            z,
            dt_bias,
            initial_states,
            cu_seqlens,
            dt_softplus,
            dt_limit,
            out,
            return_final_states,
            return_intermediate_states,
            state_dtype,
            return_track_states,
            track_seq_idx,
            track_end_locs,
        )

    import sgl_kernel  # noqa: F401

    _, final_states = torch.ops.sgl_kernel.mamba_chunk_scan_combined_cpu(
        x,
        dt,
        A,
        B,
        C,
        chunk_size,
        D,
        z,
        dt_bias,
        initial_states,
        dt_softplus,
        dt_limit[0],
        dt_limit[1],
        state_dtype,
        out,
    )
    return final_states if return_final_states else None


def selective_state_update(
    state,
    x,
    dt,
    A,
    B,
    C,
    D=None,
    z=None,
    dt_bias=None,
    dt_softplus=False,
    state_batch_indices=None,
    pad_slot_id=-1,
    out=None,
    disable_state_update=False,
    intermediate_states_buffer=None,
    cache_steps=None,
    retrieve_parent_token=None,
    intermediate_state_indices=None,
    enable_stochastic_rounding=False,
    cache_philox_rounds=0,
):
    if cache_philox_rounds < 0:
        raise ValueError("cache_philox_rounds must be non-negative.")
    if enable_stochastic_rounding and state.dtype != torch.float16:
        raise ValueError(
            "Stochastic rounding for the Mamba SSM cache requires state dtype "
            f"torch.float16, got {state.dtype}."
        )

    if state.dim() == 3:
        state = state.unsqueeze(1)
    if x.dim() == 2:
        x = x.unsqueeze(1)
    if x.dim() == 3:
        x = x.unsqueeze(1)
    if dt.dim() == 2:
        dt = dt.unsqueeze(1)
    if dt.dim() == 3:
        dt = dt.unsqueeze(1)
    if A.dim() == 2:
        A = A.unsqueeze(0)
    if B.dim() == 2:
        B = B.unsqueeze(1)
    if B.dim() == 3:
        B = B.unsqueeze(1)
    if C.dim() == 2:
        C = C.unsqueeze(1)
    if C.dim() == 3:
        C = C.unsqueeze(1)
    if D is not None and D.dim() == 1:
        D = D.unsqueeze(0)
    if z is not None:
        if z.dim() == 2:
            z = z.unsqueeze(1)
        if z.dim() == 3:
            z = z.unsqueeze(1)
    if dt_bias is not None and dt_bias.dim() == 1:
        dt_bias = dt_bias.unsqueeze(0)
    if out is None:
        out = torch.empty_like(x)
    if out.dim() == 2:
        out = out.unsqueeze(1)
    if out.dim() == 3:
        out = out.unsqueeze(1)

    _, nheads, dim, dstate = state.shape
    batch, T, _, _ = x.shape

    assert x.shape == (batch, T, nheads, dim)
    assert dt.shape == x.shape
    assert A.shape == (nheads, dim, dstate)
    ngroups = B.shape[2]
    assert nheads % ngroups == 0, "nheads must be divisible by ngroups"
    assert B.shape == (batch, T, ngroups, dstate)
    assert C.shape == B.shape
    if D is not None:
        assert D.shape == (nheads, dim)
    if z is not None:
        assert z.shape == x.shape
    if dt_bias is not None:
        assert dt_bias.shape == (nheads, dim)
    if state_batch_indices is not None:
        assert state_batch_indices.shape == (batch,)
    assert out.shape == x.shape

    if x.device.type != "cpu":
        raise ValueError("sgl_kernel.mamba.selective_state_update only supports CPU")
    if (
        intermediate_states_buffer is not None
        or retrieve_parent_token is not None
        or intermediate_state_indices is not None
        or enable_stochastic_rounding
        or cache_steps is not None
    ):
        raise NotImplementedError(
            "The native CPU selective state update does not support speculative-state caching"
        )

    import sgl_kernel  # noqa: F401

    torch.ops.sgl_kernel.selective_state_update_cpu(
        state,
        x,
        dt,
        A,
        B,
        C,
        D,
        z,
        dt_bias,
        dt_softplus,
        state_batch_indices,
        pad_slot_id,
        disable_state_update,
        out,
    )


# Names imported by sglang.srt.layers.attention.mamba.mamba on CPU.
mamba_chunk_scan_combined_cpu = mamba_chunk_scan_combined
selective_state_update_cpu = selective_state_update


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
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
    **kwargs,
):
    assert initial_state is not None, "chunk_kda_cpu requires initial_state"
    assert cu_seqlens is not None, "chunk_kda_cpu requires cu_seqlens"
    if cu_seqlens.dtype != torch.int32:
        cu_seqlens = cu_seqlens.to(torch.int32)
    if initial_state_indices is None:
        initial_state_indices = torch.arange(
            cu_seqlens.shape[0] - 1, dtype=torch.int32, device=q.device
        )
    elif initial_state_indices.dtype != torch.int32:
        initial_state_indices = initial_state_indices.to(torch.int32)
    if track_chunk_idx is not None and track_chunk_idx.dtype != torch.int32:
        track_chunk_idx = track_chunk_idx.to(torch.int32)

    core_attn_out = torch.ops.sgl_kernel.chunk_kda_cpu(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        initial_state_indices,
        cu_seqlens,
        use_qk_l2norm_in_kernel,
        A_log,
        dt_bias,
        lower_bound,
        beta_is_raw,
        track_state,
        track_chunk_idx,
        eps,
        out,
    )
    if output_intermediate_states:
        return core_attn_out, None
    return core_attn_out
