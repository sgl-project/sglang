import sys

import pytest
import sgl_kernel  # noqa: F401
import torch
import torch.nn.functional as F
from torch.nn.functional import softplus

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import precision

register_cpu_ci(est_time=7, suite="extra-test-cpu-intel")

torch.manual_seed(1234)

# [NB]: State-layout convention for this test file:
# - CPU kernel path in fla.cpp uses VK state layout, same as triton impl.
# - Torch naive reference follows KV semantics from:
#   https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/naive.py
# - Transposes in these tests only bridge VK (kernel-facing) and KV (ref-facing) views.


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6):
    """This function is intended to align with the l2norm implementation in the FLA library."""
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def torch_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32)
        for x in (query, key, value, beta, g)
    ]

    batch_size, sequence_length, num_heads, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - num_heads % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    tot_heads = num_heads + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    # reshape to chunks
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device),
        diagonal=0,
    )

    # chunk decay
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, sequence_length, k_head_dim, v_head_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device),
        diagonal=1,
    )

    # for each chunk
    for i in range(0, tot_heads // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(
                -1, -2
            )
            @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(
        core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1]
    )
    core_attn_out = core_attn_out[:, :, :num_heads]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def chunk_gated_delta_rule_update(
    query,  # [B, T, HK, K]
    key,  # [B, T, HK, K]
    value,  # [B, T, HV, V]
    g,  # [B, T, HV]
    beta,  # [B, T, HV]
    cu_seqlens,  # [N+1]
    initial_state,  # [N, HV, V, K]
    use_qk_l2norm_in_kernel,  # True
):
    num_heads = query.shape[2]
    num_value_heads = value.shape[2]
    batch_size = initial_state.shape[0]
    initial_state_kv = initial_state.transpose(-1, -2).contiguous()
    if num_value_heads // num_heads > 1:
        query = query.repeat_interleave(num_value_heads // num_heads, dim=2)
        key = key.repeat_interleave(num_value_heads // num_heads, dim=2)
    output = torch.empty_like(value)
    final_state = torch.empty_like(initial_state)
    start_q = 0
    for i in range(batch_size):
        end_q = cu_seqlens[i + 1]
        core_attn_outi, last_recurrent_state = torch_chunk_gated_delta_rule(
            query=query[:, start_q:end_q, :, :],
            key=key[:, start_q:end_q, :, :],
            value=value[:, start_q:end_q, :, :],
            g=g[:, start_q:end_q, :],
            beta=beta[:, start_q:end_q, :],
            initial_state=initial_state_kv[i],
            output_final_state=True,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        output[:, start_q:end_q, :, :] = core_attn_outi
        final_state[i] = last_recurrent_state.transpose(-1, -2).contiguous()
        start_q = end_q
    return output, final_state


def torch_recurrent_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    initial_state,
    output_final_state,
    use_qk_l2norm_in_kernel=False,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32)
        for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    core_attn_out = torch.zeros(batch_size, num_heads, sequence_length, v_head_dim).to(
        value
    )
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )

    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(
            -1
        ) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def sigmoid_gating_delta_rule_update(
    query,
    key,
    value,
    A_log,
    a,
    dt_bias,
    b,
    initial_state,
    output_final_state,
    use_qk_l2norm_in_kernel=False,
):
    beta = b.sigmoid()
    g = -A_log.float().exp() * softplus(a.float() + dt_bias)
    initial_state_kv = (
        initial_state.transpose(-1, -2).contiguous()
        if initial_state is not None
        else None
    )
    core_attn_out, last_recurrent_state = torch_recurrent_gated_delta_rule(
        query,
        key,
        value,
        g.unsqueeze(1),
        beta.unsqueeze(1),
        initial_state_kv,
        output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    if last_recurrent_state is not None:
        last_recurrent_state = last_recurrent_state.transpose(-1, -2).contiguous()
    return core_attn_out, last_recurrent_state


def torch_gdn_gating(A_log, a, b, dt_bias):
    return -A_log.float().exp() * softplus(a.float() + dt_bias).unsqueeze(
        0
    ), b.sigmoid().unsqueeze(0)


@pytest.mark.parametrize(
    ("B", "T_PER_SEQ", "HK", "HV", "K", "V", "POOL_SIZE"),
    [
        (1, 128, 3, 6, 128, 128, 17),
        (1, 128, 16, 32, 128, 128, 17),
    ],
)
def test_chunk_gated_delta_rule(B, T_PER_SEQ, HK, HV, K, V, POOL_SIZE):
    seq_lens = torch.tensor(
        [T_PER_SEQ - 7, T_PER_SEQ + 11, T_PER_SEQ - 13, T_PER_SEQ + 9],
        dtype=torch.int32,
    )
    cu_seqlens_ = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32),
            seq_lens.cumsum(dim=0, dtype=torch.int32),
        ]
    )
    T = cu_seqlens_[-1].item()
    cache_indices = torch.tensor([3, 11, 15, 7], dtype=torch.int32)
    state_slots = cache_indices
    query_ = torch.randn((B, T, HK, K), dtype=torch.bfloat16)
    key_ = torch.randn((B, T, HK, K), dtype=torch.bfloat16)
    value_ = torch.randn((B, T, HV, V), dtype=torch.bfloat16)
    g_ = F.logsigmoid(torch.randn((B, T, HV), dtype=torch.float32))
    beta_ = torch.sigmoid(torch.randn((B, T, HV), dtype=torch.bfloat16))
    initial_state_ = torch.randn((POOL_SIZE, HV, V, K), dtype=torch.float32) * 0.1

    # skip `use_qk_l2norm_in_kernel=False` case since it's not numerically stable in bfloat16
    for use_qk_l2norm_in_kernel in [True]:
        core_attn_out_ref, last_recurrent_state_ref = chunk_gated_delta_rule_update(
            query=query_,
            key=key_,
            value=value_,
            g=g_,
            beta=beta_,
            cu_seqlens=cu_seqlens_,
            initial_state=initial_state_[state_slots],
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

        query = query_.clone()
        key = key_.clone()
        value = value_.clone()
        g = g_.clone()
        beta = beta_.clone()
        cu_seqlens = cu_seqlens_.clone()
        initial_state = initial_state_.clone().transpose(-1, -2).contiguous()
        initial_state_before = initial_state.clone()

        core_attn_out = torch.ops.sgl_kernel.chunk_gated_delta_rule_cpu(
            query=query,
            key=key,
            value=value,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            head_first=False,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            initial_state_indices=cache_indices,
        )
        last_recurrent_state = initial_state[state_slots].transpose(-1, -2).contiguous()
        untouched_slots = torch.ones(POOL_SIZE, dtype=torch.bool)
        untouched_slots[state_slots] = False
        atol = rtol = precision[core_attn_out.dtype]
        torch.testing.assert_close(
            core_attn_out, core_attn_out_ref, atol=atol, rtol=rtol
        )
        torch.testing.assert_close(
            last_recurrent_state, last_recurrent_state_ref, atol=atol, rtol=rtol
        )
        returned_state = initial_state
        torch.testing.assert_close(returned_state, initial_state)
        torch.testing.assert_close(
            initial_state[untouched_slots], initial_state_before[untouched_slots]
        )


def test_chunk_gated_delta_rule_strong_decay():
    """A log decay beyond the float32 exponent range within one chunk gave NaN."""
    T, H, D = 70, 4, 128
    q, k, v = (torch.randn((1, T, H, D), dtype=torch.bfloat16) for _ in range(3))
    g = torch.tensor([-0.1, -3.0, -10.0, -100.0]).expand(1, T, H).contiguous()
    beta = torch.sigmoid(torch.randn((1, T, H), dtype=torch.bfloat16))
    state = torch.randn((1, H, D, D), dtype=torch.float32) * 0.1
    out_ref, state_ref = torch_recurrent_gated_delta_rule(
        q, k, v, g, beta, state, True, use_qk_l2norm_in_kernel=True
    )
    out = torch.ops.sgl_kernel.chunk_gated_delta_rule_cpu(
        query=q,
        key=k,
        value=v,
        g=g,
        beta=beta,
        initial_state=state,
        output_final_state=True,
        cu_seqlens=torch.tensor([0, T], dtype=torch.int32),
        head_first=False,
        use_qk_l2norm_in_kernel=True,
        initial_state_indices=torch.tensor([0], dtype=torch.int32),
    )
    atol = rtol = precision[out.dtype]
    torch.testing.assert_close(out, out_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(state, state_ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dim", [6, 32])
@pytest.mark.parametrize(
    "A_log_dtype",
    [torch.float32, torch.bfloat16],
    ids=["float32", "bfloat16"],
)
def test_fused_gdn_gating(dim, A_log_dtype):
    A_log = torch.rand(dim, dtype=A_log_dtype)
    a = torch.rand(1024, dim, dtype=torch.bfloat16)
    b = torch.rand(1024, dim, dtype=torch.bfloat16)
    dt_bias = torch.rand(dim, dtype=torch.bfloat16)

    g, beta = torch_gdn_gating(A_log, a, b, dt_bias)
    g_sgl, beta_sgl = torch.ops.sgl_kernel.fused_gdn_gating_cpu(A_log, a, b, dt_bias)
    atol = rtol = precision[g.dtype]
    atol2 = rtol2 = precision[beta.dtype]
    torch.testing.assert_close(g, g_sgl, atol=atol, rtol=rtol)
    torch.testing.assert_close(beta, beta_sgl, atol=atol2, rtol=rtol2)


@pytest.mark.parametrize(
    (
        "batch_size",
        "num_value_heads",
        "head_k_dim",
        "head_v_dim",
        "num_heads",
        "seq_len",
        "attn_tp_size",
    ),
    [
        (1, 32, 128, 128, 16, 1, 1),
        (4, 32, 128, 128, 16, 1, 1),
    ],
)
def test_fused_sigmoid_gating_delta_rule_update(
    batch_size,
    num_value_heads,
    head_k_dim,
    head_v_dim,
    num_heads,
    seq_len,
    attn_tp_size,
):
    key_dim = head_k_dim * num_heads
    value_dim = head_v_dim * num_value_heads
    mixed_qkv_dim = (key_dim * 2 + value_dim) // attn_tp_size
    mixed_qkv = torch.rand(seq_len * batch_size, mixed_qkv_dim, dtype=torch.bfloat16)
    query, key, value = torch.split(
        mixed_qkv,
        [
            key_dim // attn_tp_size,
            key_dim // attn_tp_size,
            value_dim // attn_tp_size,
        ],
        dim=-1,
    )
    query = query.view(1, batch_size, num_heads, head_k_dim)
    key = key.view(1, batch_size, num_heads, head_k_dim)
    value = value.view(1, batch_size, num_value_heads, head_v_dim)
    A_log = torch.rand(num_value_heads, dtype=torch.float32)
    a = torch.rand(batch_size, num_value_heads, dtype=torch.bfloat16)
    b = torch.rand(batch_size, num_value_heads, dtype=torch.bfloat16)
    dt_bias = torch.rand(num_value_heads, dtype=torch.bfloat16)
    ssm_states_kv = torch.rand(
        513, num_value_heads, head_k_dim, head_v_dim, dtype=torch.float32
    )
    cache_indices = torch.randint(0, 513, (batch_size,), dtype=torch.int32)
    query_start_loc = torch.arange(batch_size + 1, dtype=torch.int32)
    use_qk_l2norm_in_kernel = True
    query_ref = query.clone()
    key_ref = key.clone()
    if num_value_heads // num_heads > 1:
        query_ref = query_ref.repeat_interleave(num_value_heads // num_heads, dim=2)
        key_ref = key_ref.repeat_interleave(num_value_heads // num_heads, dim=2)
    for A_log_dtype in [torch.float32, torch.bfloat16]:
        A_log = A_log.to(A_log_dtype)
        core_attn_out_ref, last_recurrent_state_ref = sigmoid_gating_delta_rule_update(
            query_ref.transpose(0, 1),
            key_ref.transpose(0, 1),
            value.transpose(0, 1),
            A_log,
            a,
            dt_bias,
            b,
            initial_state=ssm_states_kv[cache_indices].transpose(-1, -2).contiguous(),
            output_final_state=True,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        core_attn_out = torch.ops.sgl_kernel.fused_sigmoid_gating_delta_rule_update_cpu(
            A_log=A_log,
            dt_bias=dt_bias,
            q=query,
            k=key,
            v=value,
            a=a,
            b=b,
            initial_state_source=ssm_states_kv,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            softplus_beta=1.0,
            softplus_threshold=20.0,
        )
        last_recurrent_state = (
            ssm_states_kv[cache_indices].transpose(-1, -2).contiguous()
        )
        atol = rtol = precision[core_attn_out.dtype]
        torch.testing.assert_close(
            core_attn_out, core_attn_out_ref, atol=atol, rtol=rtol
        )
        torch.testing.assert_close(
            last_recurrent_state, last_recurrent_state_ref, atol=atol, rtol=rtol
        )


def _kda_recurrent_reference(
    q,
    k,
    v,
    a,
    dt_bias,
    b,
    A_log,
    initial_state,
    state_indices,
    cu_seqlens,
    *,
    lower_bound,
    use_qk_l2norm_in_kernel=True,
    intermediate_states=None,
    intermediate_state_indices=None,
    retrieve_parent_token=None,
):
    output = torch.empty_like(v)
    scale = q.shape[-1] ** -0.5
    A_log_flat = A_log.reshape(-1).float()
    dt_bias_2d = dt_bias.reshape(v.shape[2], q.shape[-1]).float()
    a_3d = a.reshape(-1, v.shape[2], q.shape[-1]).float()
    b_2d = b.reshape(-1, v.shape[2]).float()
    for seq in range(cu_seqlens.numel() - 1):
        state = initial_state[state_indices[seq]].clone().float()
        for step, token in enumerate(
            range(int(cu_seqlens[seq]), int(cu_seqlens[seq + 1]))
        ):
            if step and retrieve_parent_token is not None:
                parent = int(retrieve_parent_token[seq, step])
                state = intermediate_states[
                    intermediate_state_indices[seq], parent
                ].clone()
            q_t = q[0, token].float()
            k_t = k[0, token].float()
            v_t = v[0, token].float()
            if use_qk_l2norm_in_kernel:
                q_t = l2norm(q_t, dim=-1, eps=1e-5)
                k_t = l2norm(k_t, dim=-1, eps=1e-5)
            if lower_bound is not None:
                gate = lower_bound * torch.sigmoid(
                    A_log_flat[:, None].exp() * (a_3d[token] + dt_bias_2d)
                )
            else:
                gate = -A_log_flat[:, None].exp() * softplus(a_3d[token] + dt_bias_2d)
            beta = b_2d[token].sigmoid()
            state = state * gate.exp().unsqueeze(-1)
            delta = (v_t - (state * k_t.unsqueeze(-1)).sum(-2)) * beta.unsqueeze(-1)
            state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
            output[0, token] = ((state * q_t.unsqueeze(-1)).sum(-2) * scale).to(q.dtype)
            if intermediate_states is not None:
                intermediate_states[intermediate_state_indices[seq], step].copy_(state)
        if intermediate_states is None:
            initial_state[state_indices[seq]].copy_(state)
    return output


def _make_kda_inputs(num_seqs=2, steps=1, num_heads=4):
    head_dim = 128
    total_tokens = num_seqs * steps
    torch.manual_seed(91)
    dim = num_heads * head_dim
    # Use split views to match KDAAttnBackend's non-contiguous Q/K/V layout.
    qkv = torch.randn(total_tokens, dim * 3, dtype=torch.bfloat16)
    q, k, v = qkv.split([dim, dim, dim], dim=-1)
    q = q.unflatten(-1, (num_heads, head_dim)).unsqueeze(0)
    k = k.unflatten(-1, (num_heads, head_dim)).unsqueeze(0)
    v = v.unflatten(-1, (num_heads, head_dim)).unsqueeze(0)
    a = torch.randn(total_tokens, num_heads, head_dim, dtype=torch.bfloat16)
    b = torch.randn(1, total_tokens, num_heads, dtype=torch.bfloat16)
    # GLM-5.3-Flash stores A_log as [1, 1, num_heads, 1].
    A_log = torch.randn(1, 1, num_heads, 1, dtype=torch.float32) * 0.1
    dt_bias = torch.randn(num_heads, head_dim, dtype=torch.float32)
    state = torch.randn(8, num_heads, head_dim, head_dim, dtype=torch.float32) * 0.1
    state_indices = torch.arange(2, 2 + num_seqs, dtype=torch.int32)
    cu_seqlens = torch.arange(0, total_tokens + 1, steps, dtype=torch.int32)
    return q, k, v, a, b, A_log, dt_bias, state, state_indices, cu_seqlens


def test_fused_kda_recurrent_decode_updates_committed_state():
    q, k, v, a, b, A_log, dt_bias, state, state_indices, cu_seqlens = _make_kda_inputs(
        num_seqs=2, steps=1, num_heads=4
    )
    state_ref = state.clone()
    output_ref = _kda_recurrent_reference(
        q,
        k,
        v,
        a,
        dt_bias,
        b,
        A_log,
        state_ref,
        state_indices,
        cu_seqlens,
        lower_bound=-5.0,
        use_qk_l2norm_in_kernel=True,
    )
    output = torch.ops.sgl_kernel.fused_sigmoid_gating_delta_rule_update_cpu(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=state,
        initial_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        is_kda=True,
        lower_bound=-5.0,
    )
    assert output.shape == v.shape
    torch.testing.assert_close(output, output_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, state_ref, atol=2e-5, rtol=2e-5)


def test_fused_kda_recurrent_softplus_and_padding_zeroed():
    # Cover lower_bound=None (KDA softplus gate) and cu_seqlens[-1] < total_tokens.
    q, k, v, a, b, A_log, dt_bias, state, state_indices, _ = _make_kda_inputs(
        num_seqs=1, steps=3, num_heads=4
    )
    cu_seqlens = torch.tensor([0, 2], dtype=torch.int32)
    state_ref = state.clone()
    output_ref = _kda_recurrent_reference(
        q,
        k,
        v,
        a,
        dt_bias,
        b,
        A_log,
        state_ref,
        state_indices,
        cu_seqlens,
        lower_bound=None,
        use_qk_l2norm_in_kernel=True,
    )
    output_ref[0, 2:].zero_()
    output = torch.ops.sgl_kernel.fused_sigmoid_gating_delta_rule_update_cpu(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=state,
        initial_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        is_kda=True,
        lower_bound=None,
    )
    assert output.shape == v.shape
    torch.testing.assert_close(output, output_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, state_ref, atol=2e-5, rtol=2e-5)


def test_fused_kda_recurrent_verify_chain_preserves_committed_state():
    q, k, v, a, b, A_log, dt_bias, state, state_indices, cu_seqlens = _make_kda_inputs(
        num_seqs=2, steps=4, num_heads=4
    )
    committed = state.clone()
    scratch = torch.zeros(3, 4, 4, 128, 128)
    scratch_ref = scratch.clone()
    scratch_indices = torch.tensor([2, 0], dtype=torch.int32)
    output_ref = _kda_recurrent_reference(
        q,
        k,
        v,
        a,
        dt_bias,
        b,
        A_log,
        state.clone(),
        state_indices,
        cu_seqlens,
        lower_bound=-5.0,
        use_qk_l2norm_in_kernel=True,
        intermediate_states=scratch_ref,
        intermediate_state_indices=scratch_indices,
    )
    output = torch.ops.sgl_kernel.fused_sigmoid_gating_delta_rule_update_cpu(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=state,
        initial_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
        is_kda=True,
        lower_bound=-5.0,
        disable_state_update=True,
        intermediate_states_buffer=scratch,
        intermediate_state_indices=scratch_indices,
        cache_steps=4,
    )
    assert output.shape == v.shape
    torch.testing.assert_close(output, output_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(scratch, scratch_ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(state, committed, atol=0, rtol=0)


@pytest.mark.parametrize("parent_dtype", [torch.int32, torch.int64])
def test_fused_kda_recurrent_verify_tree_uses_parent_state(parent_dtype):
    q, k, v, a, b, A_log, dt_bias, state, state_indices, cu_seqlens = _make_kda_inputs(
        num_seqs=2, steps=4, num_heads=4
    )
    committed = state.clone()
    parents = torch.tensor([[0, 0, 1, 0], [0, 0, 0, 2]], dtype=parent_dtype)
    scratch = torch.zeros(2, 4, 4, 128, 128)
    scratch_ref = scratch.clone()
    scratch_indices = torch.tensor([0, 1], dtype=torch.int32)
    output_ref = _kda_recurrent_reference(
        q,
        k,
        v,
        a,
        dt_bias,
        b,
        A_log,
        state.clone(),
        state_indices,
        cu_seqlens,
        lower_bound=-5.0,
        use_qk_l2norm_in_kernel=True,
        intermediate_states=scratch_ref,
        intermediate_state_indices=scratch_indices,
        retrieve_parent_token=parents,
    )
    output = torch.ops.sgl_kernel.fused_sigmoid_gating_delta_rule_update_cpu(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=state,
        initial_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
        is_kda=True,
        lower_bound=-5.0,
        disable_state_update=True,
        intermediate_states_buffer=scratch,
        intermediate_state_indices=scratch_indices,
        cache_steps=4,
        retrieve_parent_token=parents,
    )
    assert output.shape == v.shape
    torch.testing.assert_close(output, output_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(scratch, scratch_ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(state, committed, atol=0, rtol=0)


def test_fused_gdn_recurrent_verify_preserves_existing_numerics():
    steps, num_heads, head_dim = 3, 4, 128
    torch.manual_seed(37)
    q = torch.randn(1, steps, num_heads, head_dim, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    a = torch.randn(steps, num_heads, dtype=torch.bfloat16)
    b = torch.randn(steps, num_heads, dtype=torch.bfloat16)
    A_log = torch.randn(num_heads)
    dt_bias = torch.randn(num_heads, dtype=torch.bfloat16)
    state = torch.randn(4, num_heads, head_dim, head_dim) * 0.1
    committed = state.clone()
    state_indices = torch.tensor([2], dtype=torch.int32)
    scratch_indices = torch.tensor([1], dtype=torch.int32)
    cu_seqlens = torch.tensor([0, steps], dtype=torch.int32)
    scratch = torch.zeros(2, steps, num_heads, head_dim, head_dim)
    scratch_ref = torch.empty_like(scratch)
    output_ref = q.new_empty(steps, 1, num_heads, head_dim)

    recurrent = state[2].clone()
    for step in range(steps):
        q_t = l2norm(q[0, step].float(), dim=-1, eps=1e-5)
        k_t = l2norm(k[0, step].float(), dim=-1, eps=1e-5)
        gate = -A_log.float().exp() * softplus(a[step].float() + dt_bias.float())
        recurrent = recurrent * gate.exp()[:, None, None]
        beta = b[step].float().sigmoid()
        delta = (v[0, step].float() - (recurrent * k_t.unsqueeze(-1)).sum(-2)) * (
            beta.unsqueeze(-1)
        )
        recurrent = recurrent + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        output_ref[step, 0] = (
            (recurrent * q_t.unsqueeze(-1)).sum(-2).mul(head_dim**-0.5).to(q.dtype)
        )
        scratch_ref[1, step].copy_(recurrent)

    output = torch.ops.sgl_kernel.fused_sigmoid_gating_delta_rule_update_cpu(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=state,
        initial_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
        is_kda=False,
        disable_state_update=True,
        intermediate_states_buffer=scratch,
        intermediate_state_indices=scratch_indices,
        cache_steps=steps,
    )
    torch.testing.assert_close(output, output_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(scratch[1], scratch_ref[1], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(state, committed, atol=0, rtol=0)


def test_fused_kda_recurrent_verify_oversized_indices():
    q, k, v, a, b, A_log, dt_bias, state, state_indices, cu_seqlens = _make_kda_inputs(
        num_seqs=2, steps=3, num_heads=4
    )
    committed = state.clone()
    oversized_state_indices = torch.cat(
        [state_indices, torch.tensor([0, 1, 2, 3], dtype=torch.int32)]
    )
    oversized_scratch_indices = torch.tensor([3, 1, 0, 2, 4, 5], dtype=torch.int32)
    scratch = torch.zeros(4, 3, 4, 128, 128, dtype=torch.float32)
    scratch_ref = torch.zeros_like(scratch)
    output_ref = _kda_recurrent_reference(
        q,
        k,
        v,
        a,
        dt_bias,
        b,
        A_log,
        state.clone(),
        oversized_state_indices[:2],
        cu_seqlens,
        lower_bound=-5.0,
        use_qk_l2norm_in_kernel=True,
        intermediate_states=scratch_ref,
        intermediate_state_indices=oversized_scratch_indices[:2],
    )
    output = torch.ops.sgl_kernel.fused_sigmoid_gating_delta_rule_update_cpu(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=state,
        initial_state_indices=oversized_state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
        is_kda=True,
        lower_bound=-5.0,
        disable_state_update=True,
        intermediate_states_buffer=scratch,
        intermediate_state_indices=oversized_scratch_indices,
        cache_steps=3,
    )
    torch.testing.assert_close(output, output_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(scratch, scratch_ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(state, committed, atol=0, rtol=0)


def _conv1d_verify_reference(
    x,
    conv_states,
    weight,
    bias,
    conv_state_indices,
    intermediate_conv_window,
    intermediate_state_indices,
    retrieve_next_token=None,
    retrieve_next_sibling=None,
    silu_activation=True,
):
    batch, dim, seqlen = x.shape
    width = weight.shape[1]
    state_len = width - 1
    out = torch.empty_like(x)
    for bs in range(batch):
        cs_idx = int(conv_state_indices[bs])
        inter_idx = int(intermediate_state_indices[bs])
        hist = conv_states[cs_idx].clone().float()
        x_seq = x[bs].float()

        # Shift conv_states left by seqlen
        combined = torch.cat([hist, x_seq], dim=1)
        conv_states[cs_idx].copy_(combined[:, -state_len:].to(conv_states.dtype))

        parents = [t - 1 for t in range(seqlen)]
        if retrieve_next_token is not None:
            parents = [0] * seqlen
            for t in range(seqlen):
                nt = int(retrieve_next_token[bs, t])
                if 0 <= nt < seqlen:
                    parents[nt] = t
                st = int(retrieve_next_sibling[bs, t])
                if 0 <= st < seqlen:
                    parents[st] = parents[t]

        for t in range(seqlen):
            acc = bias.float().clone() if bias is not None else torch.zeros(dim)
            cur = t
            for j in range(width):
                if cur >= 0:
                    tap = x_seq[:, cur]
                elif state_len + cur >= 0:
                    tap = hist[:, state_len + cur]
                else:
                    tap = torch.zeros(dim)
                if width - 2 - j >= 0:
                    intermediate_conv_window[inter_idx, t, :, width - 2 - j].copy_(
                        tap.to(intermediate_conv_window.dtype)
                    )
                acc = acc + tap * weight[:, width - 1 - j].float()
                cur = parents[cur] if cur > 0 else cur - 1
            if silu_activation:
                acc = torch.nn.functional.silu(acc)
            out[bs, :, t].copy_(acc.to(x.dtype))
    return out


@pytest.mark.parametrize("link_dtype", [None, torch.int32, torch.int64])
@pytest.mark.parametrize("window_contiguous", [False, True])
def test_causal_conv1d_update_cpu_verify(link_dtype, window_contiguous):
    from sgl_kernel.mamba import causal_conv1d_update_cpu

    torch.manual_seed(101)
    batch, dim, seqlen, width = 2, 128, 4, 4
    num_slots = 6
    x = torch.randn(batch, seqlen, dim, dtype=torch.bfloat16).transpose(1, 2)
    conv_states = torch.randn(
        num_slots, width - 1, dim, dtype=torch.bfloat16
    ).transpose(-1, -2)
    weight = torch.randn(dim, width, dtype=torch.bfloat16)
    packed_weight = torch.ops.sgl_kernel.causal_conv1d_weight_pack(weight)
    bias = torch.randn(dim, dtype=torch.bfloat16)
    conv_state_indices = torch.tensor([3, 1], dtype=torch.int32)
    inter_indices = torch.tensor([2, 0, 4, 5], dtype=torch.int32)
    inter_window = torch.zeros(
        4, seqlen, width - 1, dim, dtype=torch.bfloat16
    ).transpose(-1, -2)
    if window_contiguous:
        # the layout of the state pool
        inter_window = inter_window.contiguous()

    retrieve_next_token = None
    retrieve_next_sibling = None
    retrieve_parent_token = None
    if link_dtype is not None:
        retrieve_next_token = torch.tensor(
            [[1, 2, -1, -1], [1, 2, -1, -1]], dtype=link_dtype
        )
        retrieve_next_sibling = torch.tensor(
            [[-1, 3, -1, -1], [-1, -1, 3, -1]], dtype=link_dtype
        )
        retrieve_parent_token = torch.full((batch, seqlen), -1, dtype=link_dtype)

    conv_states_ref = conv_states.clone()
    inter_window_ref = inter_window.clone()
    out_ref = _conv1d_verify_reference(
        x,
        conv_states_ref,
        weight,
        bias,
        conv_state_indices,
        inter_window_ref,
        inter_indices[:batch],
        retrieve_next_token=retrieve_next_token,
        retrieve_next_sibling=retrieve_next_sibling,
        silu_activation=True,
    )
    out = causal_conv1d_update_cpu(
        x,
        conv_states,
        packed_weight,
        bias,
        activation="silu",
        conv_state_indices=conv_state_indices,
        intermediate_conv_window=inter_window,
        intermediate_state_indices=inter_indices[:batch],
        retrieve_next_token=retrieve_next_token,
        retrieve_next_sibling=retrieve_next_sibling,
        retrieve_parent_token=retrieve_parent_token,
    )
    assert out.shape == x.shape
    torch.testing.assert_close(out, out_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(conv_states, conv_states_ref, atol=0, rtol=0)
    torch.testing.assert_close(inter_window, inter_window_ref, atol=0, rtol=0)
    if link_dtype is not None:
        assert retrieve_parent_token.tolist() == [[0, 0, 1, 0], [0, 0, 1, 1]]


def test_causal_conv1d_update_cpu_verify_rejects_parents_without_links():
    from sgl_kernel.mamba import causal_conv1d_update_cpu

    batch, dim, seqlen, width = 1, 64, 2, 4
    weight = torch.randn(dim, width, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="requires retrieve_next_token"):
        causal_conv1d_update_cpu(
            torch.randn(batch, dim, seqlen, dtype=torch.bfloat16),
            torch.randn(batch, dim, width - 1, dtype=torch.bfloat16),
            torch.ops.sgl_kernel.causal_conv1d_weight_pack(weight),
            None,
            activation="silu",
            conv_state_indices=None,
            retrieve_parent_token=torch.zeros(batch, seqlen, dtype=torch.int64),
        )


def _make_kda_prefill_inputs(
    seq_lens, num_heads=4, head_dim=128, pool_size=12, seed=101
):
    torch.manual_seed(seed)
    cu_seqlens = torch.tensor(
        [0, *torch.tensor(seq_lens).cumsum(0).tolist()], dtype=torch.int32
    )
    total_tokens = int(cu_seqlens[-1])
    dim = num_heads * head_dim
    # Split views match KDAAttnBackend's non-contiguous Q/K/V layout.
    qkv = torch.randn(total_tokens, dim * 3, dtype=torch.bfloat16)
    q, k, v = qkv.split([dim, dim, dim], dim=-1)
    q = q.unflatten(-1, (num_heads, head_dim)).unsqueeze(0)
    k = k.unflatten(-1, (num_heads, head_dim)).unsqueeze(0)
    v = v.unflatten(-1, (num_heads, head_dim)).unsqueeze(0)
    g = torch.randn(1, total_tokens, num_heads, head_dim, dtype=torch.bfloat16)
    beta = torch.randn(1, total_tokens, num_heads, dtype=torch.bfloat16)
    A_log = torch.randn(1, 1, num_heads, 1, dtype=torch.float32) * 0.1
    dt_bias = torch.randn(num_heads, head_dim, dtype=torch.float32)
    state = (
        torch.randn(pool_size, num_heads, head_dim, head_dim, dtype=torch.float32) * 0.1
    )
    state_indices = torch.arange(2, 2 + len(seq_lens), dtype=torch.int32)
    return q, k, v, g, beta, A_log, dt_bias, state, state_indices, cu_seqlens


@pytest.mark.parametrize(
    ("seq_lens", "num_heads", "lower_bound"),
    [
        ([57, 139, 64, 15], 4, -5.0),
        ([128, 73, 19], 8, -5.0),
        ([57, 139, 64, 15], 4, None),
    ],
)
def test_chunk_kda_cpu_matches_recurrent_reference(seq_lens, num_heads, lower_bound):
    from sgl_kernel.mamba import chunk_kda_cpu

    q, k, v, g, beta, A_log, dt_bias, state, state_indices, cu_seqlens = (
        _make_kda_prefill_inputs(seq_lens, num_heads=num_heads)
    )
    state_ref = state.clone()
    state_before = state.clone()
    output_ref = _kda_recurrent_reference(
        q,
        k,
        v,
        g.squeeze(0),
        dt_bias,
        beta,
        A_log,
        state_ref,
        state_indices,
        cu_seqlens,
        lower_bound=lower_bound,
        use_qk_l2norm_in_kernel=True,
    )
    output = chunk_kda_cpu(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=state,
        initial_state_indices=state_indices,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        beta_is_raw=True,
    )
    assert output.shape == v.shape
    untouched = torch.ones(state.shape[0], dtype=torch.bool)
    untouched[state_indices] = False
    torch.testing.assert_close(output, output_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, state_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        state[untouched], state_before[untouched], atol=0, rtol=0
    )


def test_chunk_kda_cpu_extreme_softplus_gate_no_nan():
    # Force max_span > 40 within a 16-token sub-chunk to exercise the exact fallback.
    from sgl_kernel.mamba import chunk_kda_cpu

    q, k, v, g, beta, A_log, dt_bias, state, state_indices, cu_seqlens = (
        _make_kda_prefill_inputs([35, 70], num_heads=4, seed=202)
    )
    A_log.fill_(2.0)  # exp(2.0) ~ 7.39
    g.fill_(3.0)  # softplus(3 + dt_bias) * 7.39 >> 40 across 16 tokens
    state_ref = state.clone()
    output_ref = _kda_recurrent_reference(
        q,
        k,
        v,
        g.squeeze(0),
        dt_bias,
        beta,
        A_log,
        state_ref,
        state_indices,
        cu_seqlens,
        lower_bound=None,
        use_qk_l2norm_in_kernel=True,
    )
    output = chunk_kda_cpu(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=state,
        initial_state_indices=state_indices,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=None,
        beta_is_raw=True,
    )
    assert torch.isfinite(output).all()
    assert torch.isfinite(state).all()
    torch.testing.assert_close(output, output_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, state_ref, atol=2e-2, rtol=2e-2)


def test_chunk_kda_cpu_preactivated_gate_and_beta():
    from sgl_kernel.mamba import chunk_kda_cpu

    q, k, v, g_raw, beta_raw, A_log, dt_bias, state, state_indices, cu_seqlens = (
        _make_kda_prefill_inputs([80, 45], num_heads=4, seed=303)
    )
    state_ref = state.clone()
    output_ref = _kda_recurrent_reference(
        q,
        k,
        v,
        g_raw.squeeze(0),
        dt_bias,
        beta_raw,
        A_log,
        state_ref,
        state_indices,
        cu_seqlens,
        lower_bound=-5.0,
        use_qk_l2norm_in_kernel=True,
    )
    g_act = -5.0 * torch.sigmoid(
        A_log.reshape(1, 1, -1, 1).float().exp()
        * (g_raw.float() + dt_bias.reshape(1, 1, -1, q.shape[-1]).float())
    )
    beta_act = beta_raw.float().sigmoid().to(torch.bfloat16)
    output = chunk_kda_cpu(
        q=q,
        k=k,
        v=v,
        g=g_act,
        beta=beta_act,
        initial_state=state,
        initial_state_indices=state_indices,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
        A_log=None,
        dt_bias=None,
        lower_bound=None,
        beta_is_raw=False,
    )
    torch.testing.assert_close(output, output_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, state_ref, atol=2e-2, rtol=2e-2)


def test_chunk_kda_cpu_track_state_and_sentinel_index():
    from sgl_kernel.mamba import chunk_kda_cpu

    # seq0: 100 tokens (tracked at chunk 1 = boundary 64)
    # seq1: 64 tokens (not tracked, sentinel -1 state index)
    q, k, v, g, beta, A_log, dt_bias, state, state_indices, cu_seqlens = (
        _make_kda_prefill_inputs([100, 64], num_heads=4, seed=404)
    )
    state_indices[1] = -1
    state_before = state.clone()

    # Reference state for seq0 after first 64 tokens
    state_trunc = state.clone()
    _kda_recurrent_reference(
        q[:, :64],
        k[:, :64],
        v[:, :64],
        g[0, :64],
        dt_bias,
        beta[:, :64],
        A_log,
        state_trunc,
        state_indices[:1],
        torch.tensor([0, 64], dtype=torch.int32),
        lower_bound=-5.0,
        use_qk_l2norm_in_kernel=True,
    )

    track_state = torch.zeros(2, 4, 128, 128, dtype=torch.float32)
    track_chunk_idx = torch.tensor([1, -1], dtype=torch.int32)
    output, h = chunk_kda_cpu(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=state,
        initial_state_indices=state_indices,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=-5.0,
        beta_is_raw=True,
        output_intermediate_states=True,
        track_state=track_state,
        track_chunk_idx=track_chunk_idx,
    )
    assert h is None
    assert output.shape == v.shape
    torch.testing.assert_close(
        track_state[0], state_trunc[state_indices[0]], atol=2e-2, rtol=2e-2
    )
    # Pool slots other than state_indices[0] must remain untouched
    untouched = torch.ones(state.shape[0], dtype=torch.bool)
    untouched[state_indices[0]] = False
    torch.testing.assert_close(
        state[untouched], state_before[untouched], atol=0, rtol=0
    )


def test_chunk_kda_cpu_inplace_out():
    from sgl_kernel.mamba import chunk_kda_cpu

    # Test both strided in-place out=v (qkv split layout) and pre-allocated contiguous out
    for num_heads, seq_lens in [(8, [130, 64]), (16, [256])]:
        q, k, v, g, beta, A_log, dt_bias, state, state_indices, cu_seqlens = (
            _make_kda_prefill_inputs(seq_lens, num_heads=num_heads, seed=606)
        )
        state_ref = state.clone()
        out_ref = chunk_kda_cpu(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=state_ref,
            initial_state_indices=state_indices,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=-5.0,
            beta_is_raw=True,
        )

        # Strided in-place out=v (v is a non-contiguous slice of qkv)
        state_inplace = state.clone()
        out_inplace = chunk_kda_cpu(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=state_inplace,
            initial_state_indices=state_indices,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=-5.0,
            beta_is_raw=True,
            out=v,
        )
        assert out_inplace.data_ptr() == v.data_ptr()
        torch.testing.assert_close(out_inplace, out_ref, atol=0, rtol=0)
        torch.testing.assert_close(state_inplace, state_ref, atol=0, rtol=0)


def test_causal_conv1d_fn_cpu_kda_transposed_conv_states():
    from sgl_kernel.mamba import causal_conv1d_fn_cpu

    torch.manual_seed(505)
    seq_lens = [17, 1100, 9]
    cu_seqlens = torch.tensor([0, 17, 1117, 1126], dtype=torch.int32)
    total_tokens = int(cu_seqlens[-1])
    dim = 3 * 4 * 128
    width = 4
    pool_size = 8

    mixed_qkv = torch.randn(total_tokens, dim, dtype=torch.bfloat16)
    weight = torch.randn(dim, width, dtype=torch.bfloat16)
    bias = torch.randn(dim, dtype=torch.bfloat16)
    # KDA pool stores conv states as [pool_size, width - 1, dim], passed transposed.
    conv_pool = torch.randn(pool_size, width - 1, dim, dtype=torch.bfloat16)
    conv_pool_ref = conv_pool.clone()
    cache_indices = torch.tensor([1, 5, 3], dtype=torch.int32)
    has_initial_state = torch.tensor([True, False, True], dtype=torch.bool)

    weight_packed = torch.ops.sgl_kernel.causal_conv1d_weight_pack(weight)
    out = causal_conv1d_fn_cpu(
        mixed_qkv.transpose(0, 1),
        weight_packed,
        bias,
        activation="silu",
        conv_states=conv_pool.transpose(-1, -2),
        has_initial_state=has_initial_state,
        cache_indices=cache_indices,
        query_start_loc=cu_seqlens,
        seq_lens_cpu=seq_lens,
        output_split_size=0,
    ).transpose(0, 1)

    # Reference depthwise causal conv1d + SiLU
    out_ref = torch.empty_like(mixed_qkv)
    for i, slen in enumerate(seq_lens):
        s, e = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
        x_seq = mixed_qkv[s:e].float()  # [slen, dim]
        if has_initial_state[i]:
            init = conv_pool_ref[cache_indices[i]].float()  # [width - 1, dim]
        else:
            init = torch.zeros(width - 1, dim, dtype=torch.float32)
        padded = torch.cat([init, x_seq], dim=0)  # [slen + width - 1, dim]
        conv_pool_ref[cache_indices[i]] = padded[-(width - 1) :].to(torch.bfloat16)
        y = bias.float().unsqueeze(0).expand(slen, dim).clone()
        for k_idx in range(width):
            y += padded[k_idx : k_idx + slen] * weight[:, k_idx].float().unsqueeze(0)
        out_ref[s:e] = F.silu(y).to(torch.bfloat16)

    torch.testing.assert_close(out, out_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(conv_pool, conv_pool_ref, atol=0, rtol=0)


def test_causal_conv1d_cpu_fp32_weight():
    from sgl_kernel.mamba import causal_conv1d_fn_cpu, causal_conv1d_update_cpu

    torch.manual_seed(506)
    seq_lens = [19, 70]
    cu_seqlens = torch.tensor([0, 19, 89], dtype=torch.int32)
    total_tokens = int(cu_seqlens[-1])
    # dim=96 exercises both BLOCK_N=64 and tail BLOCK_N=32 paths
    dim = 96
    width = 4
    pool_size = 6

    for use_bias in (False, True):
        mixed_qkv = torch.randn(total_tokens, dim, dtype=torch.bfloat16)
        weight = torch.randn(dim, width, dtype=torch.float32)
        bias = torch.randn(dim, dtype=torch.float32) if use_bias else None
        conv_pool = torch.randn(pool_size, width - 1, dim, dtype=torch.bfloat16)
        conv_pool_ref = conv_pool.clone()
        cache_indices = torch.tensor([2, 4], dtype=torch.int32)
        has_initial_state = torch.tensor([True, False], dtype=torch.bool)

        weight_packed = torch.ops.sgl_kernel.causal_conv1d_weight_pack(weight)
        assert weight_packed.dtype == torch.float32
        assert weight_packed.shape == weight.shape

        out = causal_conv1d_fn_cpu(
            mixed_qkv.transpose(0, 1),
            weight_packed,
            bias,
            activation="silu",
            conv_states=conv_pool.transpose(-1, -2),
            has_initial_state=has_initial_state,
            cache_indices=cache_indices,
            query_start_loc=cu_seqlens,
            seq_lens_cpu=seq_lens,
            output_split_size=0,
        ).transpose(0, 1)

        out_ref = torch.empty_like(mixed_qkv)
        for i, slen in enumerate(seq_lens):
            s, e = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
            x_seq = mixed_qkv[s:e].float()
            init = (
                conv_pool_ref[cache_indices[i]].float()
                if has_initial_state[i]
                else torch.zeros(width - 1, dim, dtype=torch.float32)
            )
            padded = torch.cat([init, x_seq], dim=0)
            conv_pool_ref[cache_indices[i]] = padded[-(width - 1) :].to(torch.bfloat16)
            y = (
                bias.unsqueeze(0).expand(slen, dim).clone()
                if bias is not None
                else torch.zeros(slen, dim, dtype=torch.float32)
            )
            for k_idx in range(width):
                y += padded[k_idx : k_idx + slen] * weight[:, k_idx].unsqueeze(0)
            out_ref[s:e] = F.silu(y).to(torch.bfloat16)

        torch.testing.assert_close(out, out_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(conv_pool, conv_pool_ref, atol=0, rtol=0)

        # Decode update step with the same packed FP32 weight
        x_dec = torch.randn(len(seq_lens), dim, dtype=torch.bfloat16)
        out_dec = causal_conv1d_update_cpu(
            x_dec,
            conv_pool.transpose(-1, -2),
            weight_packed,
            bias,
            activation="silu",
            conv_state_indices=cache_indices,
        )
        out_dec_ref = torch.empty_like(x_dec)
        for i in range(len(seq_lens)):
            st = conv_pool_ref[cache_indices[i]].float()
            win = torch.cat([st, x_dec[i : i + 1].float()], dim=0)
            conv_pool_ref[cache_indices[i]] = win[1:].to(torch.bfloat16)
            y = bias.clone() if bias is not None else torch.zeros(dim)
            for k_idx in range(width):
                y += win[k_idx] * weight[:, k_idx]
            out_dec_ref[i] = F.silu(y).to(torch.bfloat16)

        torch.testing.assert_close(out_dec, out_dec_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(conv_pool, conv_pool_ref, atol=0, rtol=0)


def test_chunk_kda_and_gdn_multi_wave():
    # Exercises > 1 wave (Hv=16 => wave_chunks=16 => 1024 tokens/wave; seqlen=1100 spans 2 waves)
    from sgl_kernel.mamba import chunk_kda_cpu

    # KDA multi-wave + track_state in wave 1 (chunk 17)
    q, k, v, g, beta, A_log, dt_bias, state, state_indices, cu_seqlens = (
        _make_kda_prefill_inputs([1100], num_heads=16, seed=606)
    )
    state_ref = state.clone()
    output_ref = _kda_recurrent_reference(
        q,
        k,
        v,
        g.squeeze(0),
        dt_bias,
        beta,
        A_log,
        state_ref,
        state_indices,
        cu_seqlens,
        lower_bound=-5.0,
        use_qk_l2norm_in_kernel=True,
    )
    track_state = torch.zeros(1, 16, 128, 128, dtype=torch.float32)
    track_chunk_idx = torch.tensor([17], dtype=torch.int32)
    output, _ = chunk_kda_cpu(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=state,
        initial_state_indices=state_indices,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=-5.0,
        beta_is_raw=True,
        output_intermediate_states=True,
        track_state=track_state,
        track_chunk_idx=track_chunk_idx,
    )
    torch.testing.assert_close(output, output_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, state_ref, atol=2e-2, rtol=2e-2)
    assert torch.isfinite(track_state).all() and track_state.abs().sum() > 0

    # GDN multi-wave (Hv=32 => wave_chunks=8 => 512 tokens/wave; seqlen=600 spans 2 waves)
    torch.manual_seed(707)
    T, H, Hv, D = 600, 16, 32, 128
    cu_gdn = torch.tensor([0, T], dtype=torch.int32)
    idx_gdn = torch.tensor([1], dtype=torch.int32)
    qg = torch.randn((1, T, H, D), dtype=torch.bfloat16)
    kg = torch.randn((1, T, H, D), dtype=torch.bfloat16)
    vg = torch.randn((1, T, Hv, D), dtype=torch.bfloat16)
    gg = F.logsigmoid(torch.randn((1, T, Hv), dtype=torch.float32))
    bg = torch.sigmoid(torch.randn((1, T, Hv), dtype=torch.bfloat16))
    sg_ref = torch.randn((4, Hv, D, D), dtype=torch.float32) * 0.1
    out_gdn_ref, last_gdn_ref = chunk_gated_delta_rule_update(
        query=qg,
        key=kg,
        value=vg,
        g=gg,
        beta=bg,
        cu_seqlens=cu_gdn,
        initial_state=sg_ref[idx_gdn],
        use_qk_l2norm_in_kernel=True,
    )
    sg = sg_ref.clone().transpose(-1, -2).contiguous()
    out_gdn = torch.ops.sgl_kernel.chunk_gated_delta_rule_cpu(
        query=qg,
        key=kg,
        value=vg,
        g=gg,
        beta=bg,
        initial_state=sg,
        output_final_state=True,
        cu_seqlens=cu_gdn,
        head_first=False,
        use_qk_l2norm_in_kernel=True,
        initial_state_indices=idx_gdn,
    )
    last_gdn = sg[idx_gdn].transpose(-1, -2).contiguous()
    atol = rtol = precision[out_gdn.dtype]
    torch.testing.assert_close(out_gdn, out_gdn_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(last_gdn, last_gdn_ref, atol=atol, rtol=rtol)


def test_chunk_gdn_fused_gating_out_reuse_and_saturated_logits():
    from sgl_kernel.mamba import chunk_gated_delta_rule_cpu

    torch.manual_seed(808)
    T, H, Hv, D = 130, 8, 16, 128
    cu = torch.tensor([0, 70, T], dtype=torch.int32)
    idx = torch.tensor([0, 2], dtype=torch.int32)
    q = torch.randn((1, T, H, D), dtype=torch.bfloat16)
    k = torch.randn((1, T, H, D), dtype=torch.bfloat16)
    v = torch.randn((1, T, Hv, D), dtype=torch.bfloat16)
    a = torch.randn((T, Hv), dtype=torch.bfloat16)
    b = torch.randn((T, Hv), dtype=torch.bfloat16)
    # Include saturated negative beta logits (< -88.7) to verify _mm512_rcp14_nr_ps stays finite.
    b[0, :4] = -200.0
    b[70, :4] = -200.0
    A_log = torch.randn(Hv, dtype=torch.float32) * 0.5
    dt_bias = torch.randn(Hv, dtype=torch.float32) * 0.5

    g_ref, beta_ref = torch_gdn_gating(A_log, a, b, dt_bias)
    s_ref = torch.randn((4, Hv, D, D), dtype=torch.float32) * 0.1
    s_unfused = s_ref.clone()
    out_unfused, _, _ = chunk_gated_delta_rule_cpu(
        q=q,
        k=k,
        v=v,
        g=g_ref,
        beta=beta_ref.to(torch.bfloat16),
        initial_state=s_unfused,
        cu_seqlens=cu,
        head_first=False,
        use_qk_l2norm_in_kernel=True,
        initial_state_indices=idx,
    )

    s_fused = s_ref.clone()
    out_buf = torch.empty((1, T, Hv, D), dtype=torch.bfloat16)
    out_fused, _, _ = chunk_gated_delta_rule_cpu(
        q=q,
        k=k,
        v=v,
        g=a,
        beta=b,
        initial_state=s_fused,
        cu_seqlens=cu,
        head_first=False,
        use_qk_l2norm_in_kernel=True,
        initial_state_indices=idx,
        out=out_buf,
        A_log=A_log,
        dt_bias=dt_bias,
        beta_is_raw=True,
    )
    assert out_fused.data_ptr() == out_buf.data_ptr()
    assert torch.isfinite(out_fused).all()
    assert torch.isfinite(s_fused).all()
    torch.testing.assert_close(out_fused, out_unfused, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(s_fused, s_unfused, atol=2e-2, rtol=2e-2)


def test_gdn_decode_fp32_dt_bias_and_kda_saturated_safe_gate():
    torch.manual_seed(909)
    B, H, Hv, D = 2, 4, 8, 128
    q = torch.randn((B, 1, H, D), dtype=torch.bfloat16)
    k = torch.randn((B, 1, H, D), dtype=torch.bfloat16)
    v = torch.randn((B, 1, Hv, D), dtype=torch.bfloat16)
    a = torch.randn((B, Hv), dtype=torch.bfloat16)
    b = torch.randn((B, Hv), dtype=torch.bfloat16)
    A_log = torch.randn(Hv, dtype=torch.float32) * 0.5
    dt_bias_bf16 = torch.randn(Hv, dtype=torch.bfloat16)
    dt_bias_fp32 = dt_bias_bf16.float()
    idx = torch.tensor([0, 1], dtype=torch.int32)
    cu = torch.tensor([0, 1, 2], dtype=torch.int32)

    s_bf16 = torch.randn((2, Hv, D, D), dtype=torch.float32) * 0.1
    s_fp32 = s_bf16.clone()
    o_bf16 = torch.ops.sgl_kernel.fused_sigmoid_gating_delta_rule_update_cpu(
        A_log=A_log,
        dt_bias=dt_bias_bf16,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=s_bf16,
        initial_state_indices=idx,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
    )
    o_fp32 = torch.ops.sgl_kernel.fused_sigmoid_gating_delta_rule_update_cpu(
        A_log=A_log,
        dt_bias=dt_bias_fp32,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=s_fp32,
        initial_state_indices=idx,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
    )
    torch.testing.assert_close(o_fp32, o_bf16, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(s_fp32, s_bf16, atol=1e-3, rtol=1e-3)

    # KDA safe gate with saturated negative logits (exp(-A*(a+dt_bias)) -> +inf): must stay finite.
    q_kda, k_kda, v_kda, a_kda, b_kda, A_kda, dt_kda, s_kda, idx_kda, cu_kda = (
        _make_kda_inputs(num_seqs=2, steps=1, num_heads=8)
    )
    a_kda.fill_(-200.0)
    s_kda_ref = s_kda.clone()
    o_kda_ref = _kda_recurrent_reference(
        q_kda,
        k_kda,
        v_kda,
        a_kda,
        dt_kda,
        b_kda,
        A_kda,
        s_kda_ref,
        idx_kda,
        cu_kda,
        lower_bound=-5.0,
        use_qk_l2norm_in_kernel=True,
    )
    o_kda = torch.ops.sgl_kernel.fused_sigmoid_gating_delta_rule_update_cpu(
        A_log=A_kda,
        dt_bias=dt_kda,
        q=q_kda,
        k=k_kda,
        v=v_kda,
        a=a_kda,
        b=b_kda,
        initial_state_source=s_kda,
        initial_state_indices=idx_kda,
        cu_seqlens=cu_kda,
        use_qk_l2norm_in_kernel=True,
        is_kda=True,
        lower_bound=-5.0,
    )
    assert torch.isfinite(o_kda).all()
    assert torch.isfinite(s_kda).all()
    torch.testing.assert_close(o_kda, o_kda_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(s_kda, s_kda_ref, atol=2e-2, rtol=2e-2)


def test_kda_intel_amx_dispatcher_safe_gate_and_inplace_verify():
    from sglang.srt.layers.attention.linear.kda_backend import KDAKernelDispatcher
    from sglang.srt.layers.attention.linear.kernels.kda_cpu import CpuKDAKernel
    from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
    from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend

    dispatcher = KDAKernelDispatcher(
        decode_backend=LinearAttnKernelBackend.INTEL_AMX,
        prefill_backend=LinearAttnKernelBackend.INTEL_AMX,
        verify_backend=LinearAttnKernelBackend.INTEL_AMX,
    )
    assert isinstance(dispatcher.decode_kernel, CpuKDAKernel)
    assert isinstance(dispatcher.decode_kernel, TritonKDAKernel)
    assert isinstance(dispatcher.verify_kernel, TritonKDAKernel)

    q, k, v, a, b, A_log, dt_bias, state, idx, cu = _make_kda_inputs(
        num_seqs=2, steps=1, num_heads=8
    )
    out_dec = dispatcher.decode(
        q,
        k,
        v,
        a,
        b,
        A_log=A_log,
        dt_bias=dt_bias,
        ssm_states=state,
        cache_indices=idx,
        query_start_loc=cu,
        lower_bound=-5.0,
    )
    assert torch.isfinite(out_dec).all()

    out_ver = dispatcher.target_verify(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        ssm_states=state,
        cache_indices=idx,
        query_start_loc=cu,
        intermediate_states_buffer=None,
        intermediate_state_indices=idx,
        cache_steps=1,
        retrieve_parent_token=None,
        lower_bound=-5.0,
        inplace_single_step=True,
    )
    assert torch.isfinite(out_ver).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
