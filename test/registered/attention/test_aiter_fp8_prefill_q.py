"""Static-Q prefill wiring, independent FP32 accuracy bounds and graph replay.

Boundary fixtures bound max output error by 2% of calibrated max |V| plus 0.005
for BF16 output rounding; saturation fixtures allow 4% and use small K descales
to keep score perturbations bounded. Both reject a sign-flipped-Q reference.
Small Q explicitly flushes to zero and checks the bounded impact of flat scores;
it is not discriminating precision evidence. This controlled numerical envelope
is not a model accuracy guarantee. The FP32 reference reads original BF16 Q.
"""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import published_topology

register_amd_ci(est_time=150, stage="base-b", runner_config="1-gpu-small-amd")


@pytest.fixture
def hip_device(monkeypatch):
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires HIP with AITER unified attention")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)


def paged_gqa_fp32(
    *,
    q,
    k,
    v,
    lengths,
    prefix_lengths,
    block_table,
    num_query_heads,
    k_scale,
    v_scale,
    scaling,
    softcap,
    window_size,
):
    result, offset = [], 0
    num_kv_heads, head_dim = k.shape[-2:]
    for request, q_len in enumerate(lengths):
        kv_len = prefix_lengths[request] + q_len
        pages = block_table[request].long()
        keys = k[pages].float().reshape(-1, num_kv_heads, head_dim)[:kv_len] * k_scale
        values = v[pages].float().reshape(-1, num_kv_heads, head_dim)[:kv_len] * v_scale
        keys = keys.repeat_interleave(num_query_heads // num_kv_heads, dim=1)
        values = values.repeat_interleave(num_query_heads // num_kv_heads, dim=1)
        queries = (
            q[offset : offset + q_len].float().reshape(q_len, num_query_heads, head_dim)
        )
        scores = torch.einsum("qhd,khd->hqk", queries, keys) * scaling
        if softcap:
            scores = softcap * torch.tanh(scores / softcap)
        q_positions = kv_len - q_len + torch.arange(q_len, device=q.device)
        k_positions = torch.arange(kv_len, device=q.device)
        allowed = k_positions[None, :] <= q_positions[:, None]
        if window_size > 0:
            allowed &= k_positions[None, :] >= q_positions[:, None] - window_size + 1
        scores.masked_fill_(~allowed[None, :, :], float("-inf"))
        result.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), values))
        offset += q_len
    return torch.cat(result).reshape_as(q)


def _case(
    monkeypatch, enabled, window, lengths, d=64, cap=0.0, mode=ForwardMode.EXTEND
):
    torch.manual_seed(sum(lengths) + d)
    device, hq, hk, page = "cuda", 32, 4, 64
    total = sum(lengths)
    pool = SimpleNamespace(
        get_v_head_dim=lambda: d,
        requires_physical_write_loc=False,
        layer_router=SimpleNamespace(sub_pool=lambda _: None),
    )
    runner = SimpleNamespace(
        device=device,
        is_draft_worker=False,
        runner_ids=None,
        kv_cache_dtype=fp8_dtype,
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            is_multimodal=False,
            num_attention_heads=hq,
            head_dim=d,
            get_num_kv_heads=lambda _: hk,
            attention_arch=AttentionArch.MHA,
            hf_config=SimpleNamespace(model_type="gpt_oss"),
        ),
        req_to_token_pool=SimpleNamespace(
            size=2,
            row_width=4096,
            req_to_token=torch.zeros(2, 4096, dtype=torch.int32, device=device),
        ),
        token_to_kv_pool=pool,
        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: pool),
    )
    with (
        published_topology(page_size=64),
        envs.SGLANG_USE_AITER_UNIFIED_ATTN.override(True),
    ):
        backend = AiterAttnBackend(runner, skip_prefill=True)
    backend.use_mla = False
    backend.kv_cache_is_vectorized_5d = False
    backend.use_triton_unified_attention = True
    backend.page_size = page
    backend.input_dtype = torch.bfloat16
    backend.kv_cache_dtype = fp8_dtype
    with envs.SGLANG_ENABLE_AITER_FP8_PREFILL_Q.override(enabled):
        backend._configure_fp8_prefill_q(model_type="gpt_oss", is_draft_worker=False)
    backend.q_scale = torch.ones(1, device=device)
    backend.k_scale = torch.tensor([0.2], device=device)
    backend.v_scale = torch.tensor([0.3], device=device)
    # Reuse a fixed page table through Muse's metadata shortcut for kernel
    # numerics; this fixture does not exercise generic page-table construction.
    backend.muse_reuse_extend_metadata = True
    backend.muse_extend_gluon = False
    block_table = torch.arange(8, device=device, dtype=torch.int32).view(2, 4)
    cu_q = torch.tensor([0, lengths[0], total], device=device, dtype=torch.int32)
    seq_lens = torch.tensor(
        [64 + lengths[0], 128 + lengths[1]], device=device, dtype=torch.int32
    )
    backend.forward_metadata = SimpleNamespace(
        kv_indices=block_table,
        swa_page_table=None,
        qo_indptr=cu_q,
        max_q_len=max(lengths),
        paged_kv_view=None,
    )
    k = torch.randn(8, page, hk, d, device=device).clamp(-10, 10).to(fp8_dtype)
    v = torch.randn(8, page, hk, d, device=device).clamp(-10, 10).to(fp8_dtype)
    backend.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(read=lambda _: SimpleNamespace(kv=lambda: (k, v)))
    )
    qkv = torch.randn(total, (hq + 2 * hk) * d, device=device, dtype=torch.bfloat16)
    q = qkv[:, : hq * d]
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=hq,
        tp_k_head_num=hk,
        tp_v_head_num=hk,
        qk_head_dim=d,
        v_head_dim=d,
        scaling=d**-0.5,
        sliding_window_size=window,
        logit_cap=cap,
        is_cross_attention=False,
        k_scale=None,
        v_scale=None,
    )
    batch = SimpleNamespace(
        forward_mode=mode,
        attn_attend_prefix_cache=False,
        out_cache_loc=None,
        extend_prefix_lens_cpu=[64, 128],
        spec_info=None,
        batch_size=2,
        seq_lens=seq_lens,
        _attn_output=torch.empty(total, hq * d, device=device, dtype=torch.bfloat16),
    )
    return backend, layer, batch, q, k, v, qkv


def _run(case, sinks=None):
    backend, layer, batch, q, *_ = case
    return backend.forward_extend(
        q, None, None, layer, batch, save_kv_cache=False, sinks=sinks
    )


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("window", [-1, 2047])
@pytest.mark.parametrize("lengths", [(2, 3), (64, 65)])
def test_static_prefill_q_reference(hip_device, monkeypatch, enabled, window, lengths):
    """Keep the exact prepared-Q check as a scale/output wiring regression."""
    from aiter.ops.triton.attention.unified_attention import unified_attention

    case = _case(monkeypatch, enabled, window, lengths)
    backend, layer, batch, q, k, v, qkv = case
    before = qkv.clone()
    sinks = torch.randn(layer.tp_q_head_num, device="cuda", dtype=torch.float32)
    actual = _run(case, sinks)
    q_ref, q_descale = backend._quantize_q_fp8(q) if enabled else (q, None)
    reference = torch.empty(
        sum(lengths),
        layer.tp_q_head_num,
        layer.qk_head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    unified_attention(
        q=q_ref.view_as(reference),
        k=k,
        v=v,
        out=reference,
        cu_seqlens_q=backend.forward_metadata.qo_indptr,
        seqused_k=batch.seq_lens,
        max_seqlen_q=max(lengths),
        max_seqlen_k=4 * backend.page_size,
        softmax_scale=layer.scaling,
        causal=True,
        window_size=((window - 1, 0) if window > 0 else (-1, -1)),
        block_table=backend.forward_metadata.kv_indices,
        softcap=layer.logit_cap,
        sinks=sinks,
        q_descale=q_descale,
        k_descale=backend.k_scale,
        v_descale=backend.v_scale,
    )
    assert actual.data_ptr() == batch._attn_output.data_ptr()
    assert torch.equal(qkv.view(torch.int16), before.view(torch.int16))
    torch.testing.assert_close(actual.view_as(reference), reference, rtol=0, atol=0)


def _fp32_reference(case, lengths):
    backend, layer, _, q, k, v, _ = case
    return paged_gqa_fp32(
        q=q,
        k=k,
        v=v,
        lengths=lengths,
        prefix_lengths=(64, 128),
        block_table=backend.forward_metadata.kv_indices,
        num_query_heads=layer.tp_q_head_num,
        k_scale=backend.k_scale,
        v_scale=backend.v_scale,
        scaling=layer.scaling,
        softcap=layer.logit_cap,
        window_size=layer.sliding_window_size,
    )


def _precision_input(case, profile):
    backend, layer, _, q, *_ = case
    shaped = q.view(q.shape[0], layer.tp_q_head_num, layer.qk_head_dim)
    if profile == "boundary":
        # BF16-representable values on both sides of e4m3 midpoints.
        values = torch.tensor(
            [1.0546875, 1.0625, 1.0703125, -1.0546875, -1.0625, -1.0703125],
            device=q.device,
        )
        shaped.copy_(
            values.repeat((shaped.numel() + 5) // 6)[: shaped.numel()].reshape_as(
                shaped
            )
        )
    elif profile == "saturation":
        shaped.zero_()
        maximum = torch.finfo(fp8_dtype).max
        shaped[..., :4] = torch.tensor(
            [2 * maximum, -2 * maximum, maximum, -maximum], device=q.device
        )
        # Large Q is deliberate; small K keeps score changes inside the stated
        # error envelope instead of asserting universal saturation accuracy.
        # Scaling K by the format maximum gives e4m3fn (448) and e4m3fnuz (240)
        # the same score range, so a wrong Q sign stays detectable on both.
        backend.k_scale.fill_(0.002 * 448.0 / maximum)
    elif profile == "small":
        # Below the round-to-zero threshold for both e4m3fn and e4m3fnuz.
        shaped.uniform_(-0.00025, 0.00025)
    else:
        raise AssertionError(profile)


def _assert_precision(case, actual, lengths, profile):
    actual = actual.clone()
    reference = _fp32_reference(case, lengths)
    backend, _, _, _, _, v, _ = case
    value_bound = (v.float() * backend.v_scale).abs().amax()
    fraction = 0.04 if profile == "saturation" else 0.02
    tolerance = fraction * value_bound + 0.005
    error = (actual.float() - reference).abs().amax()
    assert torch.isfinite(actual).all()
    assert error <= tolerance, (profile, error, tolerance)
    # The off arm uses original BF16 Q through the same outer dispatch.
    with patch.object(backend, "_fp8_prefill_q_enabled", False):
        bf16_output = _run(case).clone()
    bf16_error = (actual.float() - bf16_output.float()).abs().amax()
    assert bf16_error <= tolerance, (profile, bf16_error, tolerance)
    if profile != "small":
        # A wrong Q sign must fail the same bound, proving fixture sensitivity.
        negated_case = (*case[:3], -case[3], *case[4:])
        wrong_reference = _fp32_reference(negated_case, lengths)
        wrong_error = (wrong_reference - reference).abs().amax()
        assert wrong_error > tolerance, (profile, wrong_error, tolerance)


def _assert_small_q_flushes_to_zero(case):
    """Small-Q coverage checks flat-score impact, not distinguishable Q precision."""
    backend, _, _, q, *_ = case
    prepared_q, _ = backend._quantize_q_fp8(q)
    assert torch.count_nonzero(q) > 0
    assert torch.count_nonzero(prepared_q.float()) == 0


@pytest.mark.parametrize(
    "d,cap,window,mode,profile",
    [
        (64, 0.0, -1, ForwardMode.EXTEND, "boundary"),
        (512, 2.0, -1, ForwardMode.MIXED, "boundary"),
        (64, 2.0, 33, ForwardMode.EXTEND, "saturation"),
    ],
)
def test_static_q_bounded_against_original_q_fp32(
    hip_device, monkeypatch, d, cap, window, mode, profile
):
    lengths = (2, 3)
    case = _case(monkeypatch, True, window, lengths, d, cap, mode)
    _precision_input(case, profile)
    before = case[-1].clone()
    actual = _run(case)
    assert actual.data_ptr() == case[2]._attn_output.data_ptr()
    assert torch.equal(case[-1].view(torch.int16), before.view(torch.int16))
    _assert_precision(case, actual, lengths, profile)


def test_static_small_q_flush_to_zero_has_bounded_flat_score_impact(
    hip_device, monkeypatch
):
    """Subnormal Q flushes to zero; bound its impact without claiming discrimination."""
    lengths = (2, 3)
    case = _case(monkeypatch, True, 33, lengths, 512, 2.0, ForwardMode.MIXED)
    _precision_input(case, "small")
    before = case[-1].clone()
    _assert_small_q_flushes_to_zero(case)
    actual = _run(case)
    assert actual.data_ptr() == case[2]._attn_output.data_ptr()
    assert torch.equal(case[-1].view(torch.int16), before.view(torch.int16))
    _assert_precision(case, actual, lengths, "small")


def test_static_q_graph_replays_changed_q_and_ragged_lengths(hip_device, monkeypatch):
    case = _case(monkeypatch, True, 33, (2, 3), cap=2.0)
    _precision_input(case, "boundary")
    backend, _, batch, q, *_ = case
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            _run(case)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = _run(case)
    assert captured.data_ptr() == batch._attn_output.data_ptr()
    for lengths, profile in (
        ((2, 3), "boundary"),
        ((3, 2), "small"),
        ((2, 3), "saturation"),
    ):
        _precision_input(case, profile)
        if profile == "small":
            _assert_small_q_flushes_to_zero(case)
        backend.forward_metadata.qo_indptr.copy_(
            torch.tensor([0, lengths[0], 5], device="cuda", dtype=torch.int32)
        )
        batch.seq_lens.copy_(
            torch.tensor(
                [64 + lengths[0], 128 + lengths[1]], device="cuda", dtype=torch.int32
            )
        )
        before = q.clone()
        graph.replay()
        torch.testing.assert_close(q, before, rtol=0, atol=0)
        _assert_precision(case, captured, lengths, profile)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
