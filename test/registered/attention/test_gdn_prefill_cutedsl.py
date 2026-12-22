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
def test_gdn_chunk_cutedsl_padded_cuda_graph_replay(state_dtype: torch.dtype):
    """Padded GDNPrefillGraphMetadata tables capture cleanly in a CUDA graph,
    replay with different active sequence counts/lengths, leave padded output
    rows zero and pool slot 0 untouched, and return valid chunk states h."""
    from sglang.srt.layers.attention.linear.gdn_prefill_graph import (
        GDNPrefillGraphMetadata,
    )

    torch.manual_seed(23)
    bucket_tokens = 256
    max_seqs_cap = 16
    num_k_heads, num_v_heads = 4, 8
    head_k_dim, head_v_dim = 128, 128
    dtype = torch.bfloat16
    num_slots = 32

    meta = GDNPrefillGraphMetadata.allocate(
        num_tokens=bucket_tokens,
        max_seqs_cap=max_seqs_cap,
        track=False,
        cache_index_dtype=torch.int32,
        device=torch.device("cuda"),
    )

    q_buf = torch.zeros(
        1, bucket_tokens, num_k_heads, head_k_dim, device="cuda", dtype=dtype
    )
    k_buf = torch.zeros_like(q_buf)
    v_buf = torch.zeros(
        1, bucket_tokens, num_v_heads, head_v_dim, device="cuda", dtype=dtype
    )
    g_buf = torch.zeros(
        1, bucket_tokens, num_v_heads, device="cuda", dtype=torch.float32
    )
    beta_buf = torch.zeros_like(g_buf)
    out_buf = torch.zeros(
        bucket_tokens, num_v_heads, head_v_dim, device="cuda", dtype=dtype
    )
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

    def _fill_batch(seq_lens: list[int], slots: list[int]):
        total = sum(seq_lens)
        q_raw = F.normalize(
            torch.randn(1, total, num_k_heads, head_k_dim, device="cuda"),
            p=2,
            dim=-1,
        ).to(dtype)
        k_raw = F.normalize(
            torch.randn(1, total, num_k_heads, head_k_dim, device="cuda"),
            p=2,
            dim=-1,
        ).to(dtype)
        v_raw = torch.randn(
            1, total, num_v_heads, head_v_dim, device="cuda", dtype=dtype
        )
        g_raw = -torch.rand(1, total, num_v_heads, device="cuda") * 0.5
        beta_raw = torch.rand(1, total, num_v_heads, device="cuda")
        q_buf.zero_()
        k_buf.zero_()
        v_buf.zero_()
        g_buf.zero_()
        beta_buf.zero_()
        q_buf[:, :total] = q_raw
        k_buf[:, :total] = k_raw
        v_buf[:, :total] = v_raw
        g_buf[:, :total] = g_raw
        beta_buf[:, :total] = beta_raw
        slots_t = torch.tensor(slots, device="cuda", dtype=torch.int32)
        prefix_t = torch.ones(len(seq_lens), device="cuda", dtype=torch.int32)
        meta.fill(
            extend_seq_lens=seq_lens,
            cache_indices=slots_t,
            extend_prefix_lens=prefix_t,
            track_rows=None,
        )
        return q_raw, k_raw, v_raw, g_raw, beta_raw, slots_t

    # Warmup & capture with 2 sequences (padded tail = 14 empty seqs with PAD_SLOT_ID).
    _fill_batch([32, 64], [3, 7])
    out_buf.zero_()
    _, _, h_cap = chunk_gated_delta_rule_cutedsl(
        q=q_buf,
        k=k_buf,
        v=v_buf,
        g=g_buf,
        beta=beta_buf,
        initial_state=pool,
        cu_seqlens=meta.cu_seqlens,
        chunk_indices=meta.chunk_indices,
        chunk_offsets=meta.chunk_offsets,
        core_attn_out=out_buf,
        initial_state_indices=meta.cache_indices,
        return_intermediate_states=True,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_buf.zero_()
        g_out, _, g_h = chunk_gated_delta_rule_cutedsl(
            q=q_buf,
            k=k_buf,
            v=v_buf,
            g=g_buf,
            beta=beta_buf,
            initial_state=pool,
            cu_seqlens=meta.cu_seqlens,
            chunk_indices=meta.chunk_indices,
            chunk_offsets=meta.chunk_offsets,
            core_attn_out=out_buf,
            initial_state_indices=meta.cache_indices,
            return_intermediate_states=True,
        )
    torch.cuda.synchronize()

    # Replay with a different batch (3 seqs, non-multiple of 64, slot 0 NOT used).
    pool_ref = pool.clone()
    pool_before = pool.clone()
    replay_lens = [25, 70, 17]
    replay_slots = [5, 12, 29]
    q_raw, k_raw, v_raw, g_raw, beta_raw, slots_t = _fill_batch(
        replay_lens, replay_slots
    )
    total = sum(replay_lens)

    graph.replay()
    torch.cuda.synchronize()

    # Eager reference on the exact unpadded tensors.
    cu_ref = torch.tensor([0, 25, 95, 112], device="cuda", dtype=torch.int32)
    ci_ref, co_ref = prepare_metadata_cutedsl(cu_ref, total)
    o_ref, _, h_ref = chunk_gated_delta_rule_cutedsl(
        q=q_raw,
        k=k_raw,
        v=v_raw,
        g=g_raw,
        beta=beta_raw,
        initial_state=pool_ref,
        cu_seqlens=cu_ref,
        chunk_indices=ci_ref,
        chunk_offsets=co_ref,
        initial_state_indices=slots_t,
        return_intermediate_states=True,
    )
    torch.cuda.synchronize()

    assert torch.equal(g_out[:, :total], o_ref)
    assert torch.count_nonzero(g_out[:, total:]).item() == 0
    assert torch.equal(pool[slots_t.long()], pool_ref[slots_t.long()])
    # Slot 0 and all non-participating slots must be untouched!
    untouched = torch.ones(num_slots, dtype=torch.bool, device="cuda")
    untouched[slots_t.long()] = False
    assert torch.equal(pool[untouched], pool_before[untouched])
    # Returned chunk-boundary states h match eager on all active chunks.
    active_chunks = int(co_ref[-1].item())
    assert torch.equal(g_h[:, :active_chunks], h_ref[:, :active_chunks])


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


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
