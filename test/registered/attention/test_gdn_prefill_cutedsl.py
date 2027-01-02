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
    from sglang.kernels.ops.mamba.gdn_prefill_track import gdn_zero_padding_tail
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
    out_buf.fill_(float("nan"))
    chunk_gated_delta_rule_cutedsl(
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
    gdn_zero_padding_tail(out_buf, meta.cu_seqlens[-1:])
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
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
        gdn_zero_padding_tail(out_buf, meta.cu_seqlens[-1:])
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
    out_buf.fill_(float("nan"))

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

    # Replay an idle DP rank (0 logical sequences / 0 logical chunks):
    # output must be zeroed and the state pool untouched.
    pool_idle_before = pool.clone()
    out_buf.fill_(float("nan"))
    meta.fill(
        extend_seq_lens=[],
        cache_indices=torch.empty(0, device="cuda", dtype=torch.int32),
        extend_prefix_lens=torch.empty(0, device="cuda", dtype=torch.int32),
        track_rows=None,
    )
    assert meta.chunk_offsets[-1].item() == 0
    graph.replay()
    torch.cuda.synchronize()
    assert not torch.isnan(g_out).any()
    assert torch.count_nonzero(g_out).item() == 0
    assert torch.equal(pool, pool_idle_before)


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_gdn_backend_cutedsl_prefill_graph_nan_padding_and_idle_rank(
    state_dtype: torch.dtype,
):
    """End-to-end GDNAttnBackend._forward_extend_in_graph with CuteDSLGDNKernel:
    1) NaN-poisoned conv output tail (112 tokens in a 128-token bucket) must not
       leak NaNs into real outputs or SSM states.
    2) An idle DP rank dummy batch (full-bucket dummy sequence with slot -1) must
       produce zero logical chunks, all-zero output, and untouched pools."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from sglang.kernels.ops.mamba import causal_conv1d_triton as conv_mod
    from sglang.srt.layers.attention.linear.gdn_backend import (
        GDNAttnBackend,
        GDNKernelDispatcher,
    )
    from sglang.srt.layers.attention.linear.gdn_prefill_graph import (
        GDN_CHUNK_SIZE,
        GDNPrefillGraphMetadata,
    )
    from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
    from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace
    from sglang.srt.mem_cache.kv.decl import STATE_PART
    from sglang.srt.mem_cache.kv.router import KVLayerRouter
    from sglang.srt.model_executor.forward_mode import ForwardMode

    torch.manual_seed(31)
    bucket = 256
    max_seqs = 16
    num_k_heads, num_v_heads, head_dim, conv_w = 4, 8, 128, 4
    dim = (2 * num_k_heads + num_v_heads) * head_dim
    num_slots = 32

    def _make_layer():
        return SimpleNamespace(
            layer_id=0,
            num_q_heads=num_k_heads,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_q_dim=head_dim,
            head_k_dim=head_dim,
            head_v_dim=head_dim,
            q_dim=num_k_heads * head_dim,
            k_dim=num_k_heads * head_dim,
            v_dim=num_v_heads * head_dim,
            conv_weights=(torch.randn(dim, conv_w, device="cuda") * 0.2).to(
                torch.bfloat16
            ),
            bias=None,
            activation="silu",
            A_log=(torch.randn(num_v_heads, device="cuda") * 0.2).to(torch.float32),
            dt_bias=(torch.randn(num_v_heads, device="cuda") * 0.2).to(torch.float32),
        )

    class _TestGDNAttnBackend(GDNAttnBackend):
        def __init__(self, conv_pool, ssm_pool):
            self.state_pool = None
            cache = SimpleNamespace(conv=[conv_pool], temporal=ssm_pool)
            self.req_to_token_pool = SimpleNamespace(
                get_mamba_indices=lambda req_pool_indices: (req_pool_indices + 1).to(
                    torch.int32
                ),
            )
            self._state_ids = IdSpace(key=("state", None))
            pool = SimpleNamespace(layer_transfer_counter=None, start_layer=0)
            pool.layer_router = KVLayerRouter.from_layer_maps(pool, (), owner="full")
            pool.layer_router.bind_part(
                sub_pool="state",
                part=STATE_PART,
                view=SimpleNamespace(mamba2_layer_cache=lambda layer_id: cache),
                indices={0: 0},
            )
            self.token_to_kv_pool = pool
            self.device = torch.device("cuda")
            self._mamba_chunk_size = 64
            self.conv_states_shape = conv_pool.shape
            self.accept_count = None
            self.prefill_graph_metadata = None
            self.mis_metadata = None
            self._use_strided_target_verify_qkv = False
            self.kernel_dispatcher = GDNKernelDispatcher(
                LinearAttnKernelBackend.CUTEDSL,
                LinearAttnKernelBackend.CUTEDSL,
                LinearAttnKernelBackend.TRITON,
            )

    def _make_backend(conv_pool, ssm_pool):
        return _TestGDNAttnBackend(conv_pool, ssm_pool)

    def _make_batch(extend_lens, prefix_lens, *, idle=False):
        bs = len(extend_lens)
        starts = [sum(extend_lens[:i]) for i in range(bs)]
        return SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            logical_forward_mode=ForwardMode.IDLE if idle else ForwardMode.EXTEND,
            batch_size=bs,
            _original_batch_size=0 if idle else None,
            global_num_token_non_padded_cpu=0 if idle else sum(extend_lens),
            req_pool_indices=torch.arange(bs, device="cuda"),
            extend_seq_lens=torch.tensor(extend_lens, device="cuda", dtype=torch.int32),
            extend_prefix_lens=torch.tensor(
                prefix_lens, device="cuda", dtype=torch.int32
            ),
            extend_start_loc=torch.tensor(starts, device="cuda", dtype=torch.int32),
            extend_seq_lens_cpu=list(extend_lens),
            extend_prefix_lens_cpu=list(prefix_lens),
            tbo_parent_token_range=None,
            multi_item_delimiter_indices=None,
            mamba_track_mask=None,
            mamba_track_indices=None,
            mamba_track_seqlens=None,
            mamba_prefill_track_mask_cpu=None,
            mamba_track_seqlens_cpu=None,
        )

    layer = _make_layer()
    conv_pool = (torch.randn(num_slots, dim, conv_w - 1, device="cuda") * 0.2).to(
        torch.bfloat16
    )
    ssm_pool = (
        torch.randn(num_slots, num_v_heads, head_dim, head_dim, device="cuda") * 0.05
    ).to(state_dtype)
    backend = _make_backend(conv_pool, ssm_pool)

    mixed = torch.zeros(bucket, dim, device="cuda", dtype=torch.bfloat16)
    a = torch.zeros(bucket, num_v_heads, device="cuda", dtype=torch.bfloat16)
    b = torch.zeros(bucket, num_v_heads, device="cuda", dtype=torch.bfloat16)

    meta = GDNPrefillGraphMetadata.allocate(
        num_tokens=bucket,
        max_seqs_cap=max_seqs,
        track=False,
        cache_index_dtype=torch.int32,
        device=torch.device("cuda"),
    )
    cap_batch = _make_batch([bucket], [0])
    backend._fill_prefill_graph_metadata(
        meta=meta,
        forward_batch=cap_batch,
        cache_indices=backend._prefill_graph_cache_indices(cap_batch),
    )
    snapshot = (conv_pool.clone(), ssm_pool.clone())

    real_empty_like = conv_mod.torch.empty_like
    captured_conv_out = []

    def _nan_empty_like(t, *args, **kw):
        out = real_empty_like(t, *args, **kw)
        out.fill_(float("nan"))
        if out.shape == (dim, bucket):
            captured_conv_out.append(out)
        return out

    with patch.object(conv_mod.torch, "empty_like", side_effect=_nan_empty_like):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            backend.forward_extend(layer, cap_batch, mixed, a, b)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out = backend.forward_extend(layer, cap_batch, mixed, a, b)
    conv_out_buf = captured_conv_out[-1]
    conv_pool.copy_(snapshot[0])
    ssm_pool.copy_(snapshot[1])

    # 1) Replay 112 tokens, [65, 63] (total 128), and [127, 1] (last 1-token
    # seq loads all 63 padded rows) in a 256-token bucket with NaN-poisoned
    # input & conv tail. The bounded clear zeroes only [total : total + 63]
    # and leaves rows past total + 63 as NaN.
    for lens, prefixes in (
        ([25, 70, 17], [0, 64, 0]),
        ([65, 63], [0, 64]),
        ([127, 1], [0, 0]),
    ):
        total = sum(lens)
        mixed.fill_(float("nan"))
        a.fill_(float("nan"))
        b.fill_(float("nan"))
        mixed[:total].copy_(
            (torch.randn(total, dim, device="cuda") * 0.2).to(torch.bfloat16)
        )
        a[:total].copy_(
            (torch.randn(total, num_v_heads, device="cuda") * 0.2).to(torch.bfloat16)
        )
        b[:total].copy_(
            (torch.randn(total, num_v_heads, device="cuda") * 0.2).to(torch.bfloat16)
        )
        ref_conv, ref_ssm = conv_pool.clone(), ssm_pool.clone()
        ref_backend = _make_backend(ref_conv, ref_ssm)
        ref_batch = _make_batch(lens, prefixes)
        ref_backend.init_forward_metadata(ref_batch)
        ref_out = ref_backend.forward_extend(
            layer, ref_batch, mixed[:total], a[:total], b[:total]
        )

        replay_batch = _make_batch(lens, prefixes)
        backend._fill_prefill_graph_metadata(
            meta=meta,
            forward_batch=replay_batch,
            cache_indices=backend._prefill_graph_cache_indices(replay_batch),
        )
        graph.replay()
        torch.cuda.synchronize()

        assert not torch.isnan(g_out).any(), "NaN leaked from padding tail into output"
        assert not torch.isnan(ssm_pool).any(), (
            "NaN leaked from padding tail into SSM pool"
        )
        assert torch.equal(g_out[:, :total], ref_out[:, :total])
        assert torch.count_nonzero(g_out[:, total:]).item() == 0
        assert torch.equal(conv_pool, ref_conv)
        assert torch.equal(ssm_pool, ref_ssm)
        clear_end = min(bucket, total + GDN_CHUNK_SIZE - 1)
        conv_out_rows = conv_out_buf.transpose(0, 1)
        assert torch.count_nonzero(conv_out_rows[total:clear_end]).item() == 0
        assert torch.isnan(conv_out_rows[clear_end:]).all()

    # 2) Replay an idle DP rank (full-bucket dummy sequence with slot -1):
    # bounded post-conv clear skips all rows while output stays zero.
    idle_conv_before, idle_ssm_before = conv_pool.clone(), ssm_pool.clone()
    idle_batch = _make_batch([bucket], [0], idle=True)
    backend._fill_prefill_graph_metadata(
        meta=meta,
        forward_batch=idle_batch,
        cache_indices=backend._prefill_graph_cache_indices(idle_batch),
    )
    assert meta.chunk_offsets[-1].item() == 0
    graph.replay()
    torch.cuda.synchronize()

    assert not torch.isnan(g_out).any()
    assert torch.count_nonzero(g_out).item() == 0
    assert torch.isnan(conv_out_buf).all()
    assert torch.equal(conv_pool, idle_conv_before)
    assert torch.equal(ssm_pool, idle_ssm_before)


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


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
