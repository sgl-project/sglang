"""Correctness test for the SM100 CuTe DSL GDN prefill kernel.

Ported from vLLM PR https://github.com/vllm-project/vllm/pull/43273.
Validates ``chunk_gated_delta_rule_cutedsl`` against the
``fused_recurrent_gated_delta_rule`` Triton reference.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci

# CuteDSL prefill kernel only exists on Blackwell. Single-GPU kernel-unit
# suite is the right slot (matches existing jit_kernel test_*.py pattern).
register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10):
    pytest.skip(
        "GDN CuteDSL prefill requires CUDA SM10x (Blackwell).",
        allow_module_level=True,
    )

from sglang.kernels.ops.attention.fla.chunk import (  # noqa: E402
    chunk_gated_delta_rule,
)
from sglang.kernels.ops.attention.fla.fused_recurrent import (  # noqa: E402
    fused_recurrent_gated_delta_rule,
)
from sglang.kernels.ops.attention.fla.index import (  # noqa: E402
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from sglang.kernels.ops.attention.linear.gdn_blackwell import (  # noqa: E402
    chunk_gated_delta_rule_cutedsl,
    prepare_metadata_cutedsl,
)


@pytest.mark.parametrize("num_seqs", [1, 5, 257])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_gdn_chunk_cutedsl_correctness(num_seqs: int, state_dtype: torch.dtype):
    # Fixed per-case seed: the mean-error assertions sit close to the observed
    # error distribution (state_error.mean() threshold 6e-4 vs ~6.3e-4 seen on
    # unlucky draws in CI), so unseeded inputs make the test flaky.
    torch.manual_seed(num_seqs)
    seq_lens = torch.randint(1, 130, (num_seqs,), dtype=torch.int32)
    cu_seqlens = torch.zeros(num_seqs + 1, device="cuda", dtype=torch.int32)
    cu_seqlens[1:] = seq_lens.to(device="cuda").cumsum(0)
    total_tokens = int(cu_seqlens[-1].item())

    num_k_heads = 4
    num_v_heads = 8
    head_k_dim = 128
    head_v_dim = 128
    dtype = torch.bfloat16

    q = torch.randn(
        1, total_tokens, num_k_heads, head_k_dim, device="cuda", dtype=dtype
    )
    k = torch.randn_like(q)
    v = torch.randn(
        1, total_tokens, num_v_heads, head_v_dim, device="cuda", dtype=dtype
    )
    q = F.normalize(q.float(), p=2, dim=-1).to(dtype)
    k = F.normalize(k.float(), p=2, dim=-1).to(dtype)
    a = torch.randn(1, total_tokens, num_v_heads, device="cuda", dtype=dtype)
    b = torch.randn(1, total_tokens, num_v_heads, device="cuda", dtype=dtype)

    # Match upstream FLA GatedDeltaNet synthetic init.
    A = torch.empty(num_v_heads, device="cuda", dtype=torch.float32).uniform_(0, 16)
    A_log = torch.log(A)
    dt = torch.exp(
        torch.rand(num_v_heads, device="cuda", dtype=torch.float32)
        * (math.log(0.1) - math.log(0.001))
        + math.log(0.001)
    )
    dt = torch.clamp(dt, min=1e-4)
    dt_bias = dt + torch.log(-torch.expm1(-dt))
    g = -A_log.exp().view(1, 1, num_v_heads) * F.softplus(
        a.float() + dt_bias.view(1, 1, num_v_heads)
    )
    beta = torch.sigmoid(b.float())
    initial_state = (
        torch.randn(
            num_seqs,
            num_v_heads,
            head_v_dim,
            head_k_dim,
            device="cuda",
            dtype=state_dtype,
        )
        * 0.05
    )

    # Metadata kernel matches the FLA reference helpers.
    chunk_indices, chunk_offsets = prepare_metadata_cutedsl(cu_seqlens, total_tokens)
    torch.cuda.synchronize()

    expected_indices = prepare_chunk_indices(cu_seqlens, 64)
    expected_offsets = prepare_chunk_offsets(cu_seqlens, 64)
    total_chunks = int(expected_offsets[-1].item())

    torch.testing.assert_close(chunk_offsets, expected_offsets.to(torch.int32))
    torch.testing.assert_close(chunk_indices[:total_chunks], expected_indices)

    # Reference: token-by-token recurrent kernel returns (o, final_state).
    # Recurrent path needs float32 state, so cast initial_state for the call.
    ref_o, ref_state = fused_recurrent_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state.to(torch.float32),
        output_final_state=True,
        cu_seqlens=cu_seqlens.to(torch.int64),
        use_qk_l2norm_in_kernel=False,
    )

    actual_core_attn_out = torch.empty(
        total_tokens, num_v_heads, head_v_dim, device="cuda", dtype=dtype
    )
    actual_o, actual_state = chunk_gated_delta_rule_cutedsl(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        core_attn_out=actual_core_attn_out,
    )
    torch.cuda.synchronize()

    o_error = (actual_o.float() - ref_o.float()).abs()
    state_error = (
        actual_state.float() - ref_state.to(actual_state.dtype).float()
    ).abs()
    assert o_error.max().item() < 2e-3
    assert o_error.mean().item() < 6e-5
    assert state_error.max().item() < 2e-2
    assert state_error.mean().item() < 6e-4
    core_attn_out_error = (
        actual_core_attn_out.float() - actual_o.squeeze(0).float()
    ).abs()
    assert core_attn_out_error.max().item() == 0

    no_buffer_o, no_buffer_state = chunk_gated_delta_rule_cutedsl(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )
    torch.cuda.synchronize()

    no_buffer_o_error = (no_buffer_o.float() - ref_o.float()).abs()
    no_buffer_state_error = (
        no_buffer_state.float() - ref_state.to(no_buffer_state.dtype).float()
    ).abs()
    buffer_o_error = (no_buffer_o.float() - actual_o.float()).abs()
    buffer_state_error = (
        no_buffer_state.float() - actual_state.to(no_buffer_state.dtype).float()
    ).abs()
    assert no_buffer_o_error.max().item() < 2e-3
    assert no_buffer_o_error.mean().item() < 6e-5
    assert no_buffer_state_error.max().item() < 2e-2
    assert no_buffer_state_error.mean().item() < 6e-4
    assert buffer_o_error.max().item() == 0
    assert buffer_state_error.max().item() == 0


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_gdn_chunk_cutedsl_pool_mode_matches_dense(state_dtype: torch.dtype):
    """Pool mode (initial_state_indices) must reproduce the dense gather/scatter
    path bit-for-bit: same o, same final-state rows written in place at the
    indexed pool slots, and every other pool row untouched."""
    torch.manual_seed(11)
    num_seqs = 5
    seq_lens = torch.randint(1, 130, (num_seqs,), dtype=torch.int32)
    cu_seqlens = torch.zeros(num_seqs + 1, device="cuda", dtype=torch.int32)
    cu_seqlens[1:] = seq_lens.to(device="cuda").cumsum(0)
    total_tokens = int(cu_seqlens[-1].item())

    num_k_heads = 4
    num_v_heads = 8
    head_k_dim = 128
    head_v_dim = 128
    dtype = torch.bfloat16

    q = torch.randn(
        1, total_tokens, num_k_heads, head_k_dim, device="cuda", dtype=dtype
    )
    k = torch.randn_like(q)
    v = torch.randn(
        1, total_tokens, num_v_heads, head_v_dim, device="cuda", dtype=dtype
    )
    q = F.normalize(q.float(), p=2, dim=-1).to(dtype)
    k = F.normalize(k.float(), p=2, dim=-1).to(dtype)
    a = torch.randn(1, total_tokens, num_v_heads, device="cuda", dtype=dtype)
    b = torch.randn(1, total_tokens, num_v_heads, device="cuda", dtype=dtype)
    A = torch.empty(num_v_heads, device="cuda", dtype=torch.float32).uniform_(0, 16)
    A_log = torch.log(A)
    dt = torch.exp(
        torch.rand(num_v_heads, device="cuda", dtype=torch.float32)
        * (math.log(0.1) - math.log(0.001))
        + math.log(0.001)
    )
    dt = torch.clamp(dt, min=1e-4)
    dt_bias = dt + torch.log(-torch.expm1(-dt))
    g = -A_log.exp().view(1, 1, num_v_heads) * F.softplus(
        a.float() + dt_bias.view(1, 1, num_v_heads)
    )
    beta = torch.sigmoid(b.float())
    h0_dense = (
        torch.randn(
            num_seqs,
            num_v_heads,
            head_v_dim,
            head_k_dim,
            device="cuda",
            dtype=state_dtype,
        )
        * 0.05
    )

    # Same states scattered into a larger pool at shuffled slots.
    num_slots = 64
    pool = (
        torch.randn(
            num_slots,
            num_v_heads,
            head_v_dim,
            head_k_dim,
            device="cuda",
            dtype=state_dtype,
        )
        * 0.05
    )
    slots = torch.randperm(num_slots, device="cuda")[:num_seqs].to(torch.int32)
    pool[slots.long()] = h0_dense
    pool_before = pool.clone()

    chunk_indices, chunk_offsets = prepare_metadata_cutedsl(cu_seqlens, total_tokens)

    o_dense, ht_dense = chunk_gated_delta_rule_cutedsl(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=h0_dense.clone(),
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )
    o_pool, ht_pool = chunk_gated_delta_rule_cutedsl(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=pool,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        initial_state_indices=slots,
    )
    torch.cuda.synchronize()

    # Same kernels and math; only the state addressing differs -> bit-identical.
    assert ht_pool is pool
    assert torch.equal(o_pool, o_dense)
    assert torch.equal(pool[slots.long()], ht_dense)
    untouched = torch.ones(num_slots, dtype=torch.bool, device="cuda")
    untouched[slots.long()] = False
    assert torch.equal(pool[untouched], pool_before[untouched])


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_gdn_chunk_cutedsl_intermediate_states_match_fla(state_dtype: torch.dtype):
    """Per-chunk entering states h match Triton FLA for extra_buffer radix tracking."""
    torch.manual_seed(17)
    seq_lens = torch.tensor([100, 150, 75], dtype=torch.int32)
    num_seqs = len(seq_lens)
    cu_seqlens = torch.zeros(num_seqs + 1, device="cuda", dtype=torch.int32)
    cu_seqlens[1:] = seq_lens.to(device="cuda").cumsum(0)
    total_tokens = int(cu_seqlens[-1].item())

    num_k_heads = 4
    num_v_heads = 8
    head_k_dim = 128
    head_v_dim = 128
    dtype = torch.bfloat16

    q = F.normalize(
        torch.randn(1, total_tokens, num_k_heads, head_k_dim, device="cuda").float(),
        p=2,
        dim=-1,
    ).to(dtype)
    k = F.normalize(
        torch.randn(1, total_tokens, num_k_heads, head_k_dim, device="cuda").float(),
        p=2,
        dim=-1,
    ).to(dtype)
    v = torch.randn(
        1, total_tokens, num_v_heads, head_v_dim, device="cuda", dtype=dtype
    )
    g = (
        -torch.rand(1, total_tokens, num_v_heads, device="cuda", dtype=torch.float32)
        * 0.1
    )
    beta = torch.sigmoid(
        torch.randn(1, total_tokens, num_v_heads, device="cuda", dtype=torch.float32)
    )
    pool = (
        torch.randn(
            16, num_v_heads, head_v_dim, head_k_dim, device="cuda", dtype=state_dtype
        )
        * 0.05
    )
    slots = torch.tensor([3, 7, 11], device="cuda", dtype=torch.int32)

    chunk_indices, chunk_offsets = prepare_metadata_cutedsl(cu_seqlens, total_tokens)
    total_chunks = int(chunk_offsets[-1].item())

    _, _, ref_h = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=pool.clone(),
        initial_state_indices=slots,
        cu_seqlens=cu_seqlens.to(torch.int64),
        head_first=False,
        use_qk_l2norm_in_kernel=False,
    )
    _, _, actual_h = chunk_gated_delta_rule_cutedsl(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=pool.clone(),
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        initial_state_indices=slots,
        return_intermediate_states=True,
    )
    torch.cuda.synchronize()

    assert actual_h.shape[0] == 1
    assert actual_h.shape[1] >= total_chunks
    assert actual_h.shape[2:] == (num_v_heads, head_v_dim, head_k_dim)
    h_err = (actual_h[:, :total_chunks].float() - ref_h[:, :total_chunks].float()).abs()
    assert h_err.mean().item() < 1e-3, f"h mean err too large: {h_err.mean().item()}"
    assert h_err.max().item() < 2e-2, f"h max err too large: {h_err.max().item()}"


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_gdn_chunk_cutedsl_intermediate_states_match_recurrent(
    state_dtype: torch.dtype,
):
    """Edge cases for ``return_intermediate_states``: sequence lengths of 1, an
    exact chunk multiple and one token past it. Row ``chunk_offsets[i] + c`` must
    be sequence ``i``'s exact state after its first ``64 * c`` tokens (checked
    against the token-by-token recurrent kernel), row ``chunk_offsets[i]`` is the
    initial state itself, and requesting the states changes neither the output
    nor the state pool."""
    torch.manual_seed(7)
    num_seqs = 5
    chunk_size = 64
    seq_lens = torch.tensor([1, 64, 65, 200, 129], dtype=torch.int32)
    cu_seqlens = torch.zeros(num_seqs + 1, device="cuda", dtype=torch.int32)
    cu_seqlens[1:] = seq_lens.to(device="cuda").cumsum(0)
    total_tokens = int(cu_seqlens[-1].item())

    num_k_heads = 4
    num_v_heads = 8
    head_k_dim = 128
    head_v_dim = 128
    dtype = torch.bfloat16

    q = torch.randn(
        1, total_tokens, num_k_heads, head_k_dim, device="cuda", dtype=dtype
    )
    k = torch.randn_like(q)
    v = torch.randn(
        1, total_tokens, num_v_heads, head_v_dim, device="cuda", dtype=dtype
    )
    q = F.normalize(q.float(), p=2, dim=-1).to(dtype)
    k = F.normalize(k.float(), p=2, dim=-1).to(dtype)
    a = torch.randn(1, total_tokens, num_v_heads, device="cuda", dtype=dtype)
    b = torch.randn(1, total_tokens, num_v_heads, device="cuda", dtype=dtype)
    A = torch.empty(num_v_heads, device="cuda", dtype=torch.float32).uniform_(0, 16)
    A_log = torch.log(A)
    dt = torch.exp(
        torch.rand(num_v_heads, device="cuda", dtype=torch.float32)
        * (math.log(0.1) - math.log(0.001))
        + math.log(0.001)
    )
    dt = torch.clamp(dt, min=1e-4)
    dt_bias = dt + torch.log(-torch.expm1(-dt))
    g = -A_log.exp().view(1, 1, num_v_heads) * F.softplus(
        a.float() + dt_bias.view(1, 1, num_v_heads)
    )
    beta = torch.sigmoid(b.float())

    num_slots = 16
    pool = (
        torch.randn(
            num_slots,
            num_v_heads,
            head_v_dim,
            head_k_dim,
            device="cuda",
            dtype=state_dtype,
        )
        * 0.05
    )
    slots = torch.randperm(num_slots, device="cuda")[:num_seqs].to(torch.int32)
    h0 = pool[slots.long()].clone()

    chunk_indices, chunk_offsets = prepare_metadata_cutedsl(cu_seqlens, total_tokens)
    kwargs = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        initial_state_indices=slots,
    )
    pool_plain = pool.clone()
    o_plain, _ = chunk_gated_delta_rule_cutedsl(initial_state=pool_plain, **kwargs)
    o, ht, h = chunk_gated_delta_rule_cutedsl(
        initial_state=pool, return_intermediate_states=True, **kwargs
    )
    torch.cuda.synchronize()

    assert ht is pool
    assert torch.equal(o, o_plain)
    assert torch.equal(pool, pool_plain)
    assert h.shape[0] == 1
    h = h[0]
    assert h.dtype == dtype
    assert h.shape[1:] == (num_v_heads, head_v_dim, head_k_dim)

    # Reference: the state after the first 64 * c tokens of each sequence,
    # from the token-by-token recurrent kernel on the truncated prefixes.
    ref_rows, ref_seq, ref_lens = [], [], []
    offsets = chunk_offsets.tolist()
    for i, n in enumerate(seq_lens.tolist()):
        for c in range((n + chunk_size - 1) // chunk_size):
            ref_rows.append(offsets[i] + c)
            ref_seq.append(i)
            ref_lens.append(c * chunk_size)
    starts = cu_seqlens[:-1].tolist()
    token_idx = torch.cat(
        [
            torch.arange(starts[i], starts[i] + n, device="cuda")
            for i, n in zip(ref_seq, ref_lens)
        ]
    )
    ref_cu = torch.zeros(len(ref_lens) + 1, device="cuda", dtype=torch.int64)
    ref_cu[1:] = torch.tensor(ref_lens, device="cuda").cumsum(0)
    _, ref_h = fused_recurrent_gated_delta_rule(
        q=q[:, token_idx],
        k=k[:, token_idx],
        v=v[:, token_idx],
        g=g[:, token_idx],
        beta=beta[:, token_idx],
        initial_state=h0[ref_seq].to(torch.float32),
        output_final_state=True,
        cu_seqlens=ref_cu,
        use_qk_l2norm_in_kernel=False,
    )

    actual_h = h[ref_rows].float()
    h_error = (actual_h - ref_h.to(dtype).float()).abs()
    assert h_error.max().item() < 2e-2
    assert h_error.mean().item() < 6e-4
    # Row chunk_offsets[i] is the initial state itself.
    first_rows = torch.tensor(offsets[:-1], device="cuda")
    assert torch.equal(h[first_rows], h0.to(dtype))


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_gdn_chunk_cutedsl_correlated_long_sequence_stable(state_dtype: torch.dtype):
    """Correlated keys with slow decay and high beta must stay finite and
    match the recurrent reference across many chunks."""
    torch.manual_seed(7)
    seq_len = 4096
    num_k_heads, num_v_heads = 4, 8
    head_k_dim, head_v_dim = 128, 128
    dtype = torch.bfloat16

    base_k = torch.randn(1, 1, num_k_heads, head_k_dim, device="cuda")
    k = F.normalize(
        base_k + 0.15 * torch.randn(1, seq_len, num_k_heads, head_k_dim, device="cuda"),
        p=2,
        dim=-1,
    ).to(dtype)
    q = F.normalize(
        torch.randn(1, seq_len, num_k_heads, head_k_dim, device="cuda"),
        p=2,
        dim=-1,
    ).to(dtype)
    v = (
        torch.randn(1, seq_len, num_v_heads, head_v_dim, device="cuda", dtype=dtype)
        * 0.5
    )
    g = -torch.rand(1, seq_len, num_v_heads, device="cuda", dtype=torch.float32) * 0.04
    beta = 0.85 + 0.12 * torch.rand(
        1, seq_len, num_v_heads, device="cuda", dtype=torch.float32
    )
    h0 = torch.zeros(
        1, num_v_heads, head_v_dim, head_k_dim, device="cuda", dtype=state_dtype
    )
    cu_seqlens = torch.tensor([0, seq_len], device="cuda", dtype=torch.int32)
    chunk_indices, chunk_offsets = prepare_metadata_cutedsl(cu_seqlens, seq_len)

    ref_o, ref_state = fused_recurrent_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=h0.to(torch.float32),
        output_final_state=True,
        cu_seqlens=cu_seqlens.to(torch.int64),
        use_qk_l2norm_in_kernel=False,
    )
    actual_o, actual_state = chunk_gated_delta_rule_cutedsl(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=h0.clone(),
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )
    torch.cuda.synchronize()

    assert torch.isfinite(actual_o).all()
    assert torch.isfinite(actual_state).all()
    o_error = (actual_o.float() - ref_o.float()).abs()
    state_error = (
        actual_state.float() - ref_state.to(actual_state.dtype).float()
    ).abs()
    assert o_error.max().item() < 2e-3
    assert o_error.mean().item() < 1e-4
    assert state_error.max().item() < 2e-2
    assert state_error.mean().item() < 1.2e-3


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_gdn_chunk_cutedsl_direct_pool_track_state(state_dtype: torch.dtype):
    """Direct-pool prefix-cache tracking writes each tracked sequence's
    chunk-boundary state directly into ``initial_state[track_state_indices[i]]``
    in the pool's native dtype (preserving FP32 precision without BF16 rounding),
    matches truncated-prefix final states, covers chunk 0 / interior / final
    boundaries, leaves untracked and negative slots untouched, and does not
    perturb ``o`` or live final states."""
    torch.manual_seed(41351)
    chunk_size = 64
    # 5 sequences covering:
    #   seq 0 (len=100): track chunk 1 (interior unaligned, after 64 tokens)
    #   seq 1 (len=192): track chunk 3 (exact final boundary, after 192 tokens)
    #   seq 2 (len=70):  track chunk 0 (initial state before chunk 0)
    #   seq 3 (len=150): untracked (track_chunk_idx = -1, valid slot)
    #   seq 4 (len=90):  untracked via negative slot (track_state_indices = -1)
    seq_lens = torch.tensor([100, 192, 70, 150, 90], dtype=torch.int32)
    num_seqs = len(seq_lens)
    cu_seqlens = torch.zeros(num_seqs + 1, device="cuda", dtype=torch.int32)
    cu_seqlens[1:] = seq_lens.to(device="cuda").cumsum(0)
    total_tokens = int(cu_seqlens[-1].item())

    num_k_heads, num_v_heads = 4, 8
    head_k_dim, head_v_dim = 128, 128
    dtype = torch.bfloat16

    q = F.normalize(
        torch.randn(1, total_tokens, num_k_heads, head_k_dim, device="cuda").float(),
        p=2,
        dim=-1,
    ).to(dtype)
    k = F.normalize(
        torch.randn(1, total_tokens, num_k_heads, head_k_dim, device="cuda").float(),
        p=2,
        dim=-1,
    ).to(dtype)
    v = torch.randn(
        1, total_tokens, num_v_heads, head_v_dim, device="cuda", dtype=dtype
    )
    g = (
        -torch.rand(1, total_tokens, num_v_heads, device="cuda", dtype=torch.float32)
        * 0.1
    )
    beta = torch.sigmoid(
        torch.randn(1, total_tokens, num_v_heads, device="cuda", dtype=torch.float32)
    )

    num_slots = 24
    pool = (
        torch.randn(
            num_slots,
            num_v_heads,
            head_v_dim,
            head_k_dim,
            device="cuda",
            dtype=state_dtype,
        )
        * 0.05
    )
    live_slots = torch.tensor([1, 3, 5, 7, 9], device="cuda", dtype=torch.int32)
    track_slots = torch.tensor([12, 14, 16, 18, -1], device="cuda", dtype=torch.int32)
    track_chunks = torch.tensor([1, 3, 0, -1, 1], device="cuda", dtype=torch.int32)
    pool_before = pool.clone()

    chunk_indices, chunk_offsets = prepare_metadata_cutedsl(cu_seqlens, total_tokens)
    kwargs = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        initial_state_indices=live_slots,
    )

    pool_plain = pool.clone()
    o_plain, _ = chunk_gated_delta_rule_cutedsl(initial_state=pool_plain, **kwargs)
    o_track, ht_track = chunk_gated_delta_rule_cutedsl(
        initial_state=pool,
        track_chunk_idx=track_chunks,
        track_state_indices=track_slots,
        **kwargs,
    )
    torch.cuda.synchronize()

    assert ht_track is pool
    assert torch.equal(o_track, o_plain)
    assert torch.equal(pool[live_slots.long()], pool_plain[live_slots.long()])

    # Untracked slots (including slot 18 whose track_chunk_idx == -1) stay untouched.
    modified = {1, 3, 5, 7, 9, 12, 14, 16}
    for slot in range(num_slots):
        if slot not in modified:
            assert torch.equal(pool[slot], pool_before[slot]), f"slot {slot} mutated"

    # seq 2 (track_chunk == 0): exact copy of initial state before chunk 0.
    assert torch.equal(pool[16], pool_before[5])
    # seq 1 (track_chunk == num_chunks == 3): exact copy of final state.
    assert torch.equal(pool[14], pool[3])

    # seq 0 (track_chunk == 1): bit-exact match with a 64-token truncated run.
    trunc_cu = torch.tensor([0, chunk_size], device="cuda", dtype=torch.int32)
    trunc_ci, trunc_co = prepare_metadata_cutedsl(trunc_cu, chunk_size)
    trunc_pool = pool_before[1:2].clone()
    _, trunc_ht = chunk_gated_delta_rule_cutedsl(
        q=q[:, :chunk_size],
        k=k[:, :chunk_size],
        v=v[:, :chunk_size],
        g=g[:, :chunk_size],
        beta=beta[:, :chunk_size],
        initial_state=trunc_pool,
        cu_seqlens=trunc_cu,
        chunk_indices=trunc_ci,
        chunk_offsets=trunc_co,
    )
    torch.cuda.synchronize()
    assert torch.equal(pool[12], trunc_ht[0])
    if state_dtype == torch.float32:
        # Must preserve FP32 precision rather than BF16-rounded per-chunk h.
        assert not torch.equal(pool[12], pool[12].to(torch.bfloat16).float())


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
