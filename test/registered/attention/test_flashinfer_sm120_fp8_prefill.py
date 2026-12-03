"""SM120 FP8 extend attention through FlashInfer's cute-dsl-prims backend."""

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b", runner_config="1-gpu-small")

if not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)):
    pytest.skip(
        "cute-dsl-prims FP8 prefill requires CUDA SM 12.0.", allow_module_level=True
    )

from flashinfer import BatchPrefillWithRaggedKVCacheWrapper  # noqa: E402

from sglang.srt.layers.attention.flashinfer_sm120_fp8_prefill import (  # noqa: E402
    plan_sm120_fp8_prefill,
    run_sm120_fp8_prefill,
)

FP8 = torch.float8_e4m3fn


def _indptr(lens: list[int]) -> torch.Tensor:
    return torch.tensor([0] + lens, dtype=torch.int32, device="cuda").cumsum(
        0, dtype=torch.int32
    )


def _reference(q, k_pool, v_pool, kv_indices, extend_lens, seq_lens, scales):
    """FP32 attention of FP8-rounded Q over dequantized cache K/V, with each
    request's new tokens at the end of its sequence (bottom-right causal)."""
    sm_scale, k_scale, v_scale = scales
    num_kv_heads = k_pool.shape[1]
    outs, q_start, kv_start = [], 0, 0
    for q_len, kv_len in zip(extend_lens, seq_lens):
        q_i = q[q_start : q_start + q_len].to(FP8).float()
        ids = kv_indices[kv_start : kv_start + kv_len].long()
        group = q_i.shape[1] // num_kv_heads
        k_i = (k_pool[ids].float() * k_scale).repeat_interleave(group, dim=1)
        v_i = (v_pool[ids].float() * v_scale).repeat_interleave(group, dim=1)
        logits = torch.einsum("qhd,khd->hqk", q_i, k_i) * sm_scale
        rows = torch.arange(q_len, device="cuda")[:, None] + (kv_len - q_len)
        visible = torch.arange(kv_len, device="cuda")[None, :] <= rows
        logits.masked_fill_(~visible, float("-inf"))
        outs.append(torch.einsum("hqk,khd->qhd", logits.softmax(-1), v_i))
        q_start += q_len
        kv_start += kv_len
    return torch.cat(outs)


@pytest.mark.parametrize(
    "num_qo_heads,num_kv_heads,head_dim", [(16, 2, 256), (32, 8, 128)]
)
def test_extend_over_cached_prefix_matches_reference(
    num_qo_heads, num_kv_heads, head_dim
):
    """Cold prefill, a long cached prefix and a one-token extend in one batch,
    with K/V scattered over the pool and non-default sm/k/v scales: the
    gather order, the bottom-right causal alignment and the scale folding
    must all hold for the output to match."""
    torch.manual_seed(0)
    extend_lens = [300, 257, 1]
    seq_lens = [300, 1257, 38]
    scales = (0.07, 0.5, 2.0)
    total_kv = sum(seq_lens)
    pool_size = total_kv + 512

    k_pool = (
        torch.randn(pool_size, num_kv_heads, head_dim, device="cuda") / scales[1]
    ).to(FP8)
    v_pool = (
        torch.randn(pool_size, num_kv_heads, head_dim, device="cuda") / scales[2]
    ).to(FP8)
    kv_indices = torch.randperm(pool_size, device="cuda")[:total_kv].to(torch.int32)
    # The paged plan's index buffer carries slack past the live entries.
    kv_indices_buf = torch.cat(
        [kv_indices, torch.zeros(256, dtype=torch.int32, device="cuda")]
    )
    q = torch.randn(
        sum(extend_lens), num_qo_heads * head_dim, dtype=torch.bfloat16, device="cuda"
    )

    wrapper = BatchPrefillWithRaggedKVCacheWrapper(
        torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda"),
        "NHD",
        backend="cute-dsl-prims",
    )
    plan = plan_sm120_fp8_prefill(
        wrapper,
        qo_indptr=_indptr(extend_lens),
        kv_indptr=_indptr(seq_lens),
        kv_indices=kv_indices_buf,
        extend_seq_lens_cpu=extend_lens,
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        o_dtype=torch.bfloat16,
    )
    out = run_sm120_fp8_prefill(
        plan,
        q=q,
        k_cache=k_pool,
        v_cache=v_pool,
        sm_scale=scales[0],
        k_scale=scales[1],
        v_scale=scales[2],
    )

    ref = _reference(
        q.view(-1, num_qo_heads, head_dim),
        k_pool,
        v_pool,
        kv_indices,
        extend_lens,
        seq_lens,
        scales,
    )
    assert out.shape == ref.shape and out.dtype == torch.bfloat16
    rel_err = ((out.float() - ref).norm() / ref.norm()).item()
    assert rel_err < 0.05, rel_err
