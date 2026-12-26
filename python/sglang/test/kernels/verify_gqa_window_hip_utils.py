"""Shared test helpers for ROCm gfx950 split-KV windowed GQA verify tests."""

from __future__ import annotations

import torch

from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.kernels.ops.attention.verify_gqa_window_hip import verify_gqa_window_hip_fwd

BF16_ATOL = 2e-2
BF16_RTOL = 1e-2


def build_verify_gqa_inputs(
    prefix_lens,
    l_ext,
    h_q,
    head_dim,
    v_head_dim,
    h_kv=1,
    cache_dtype=torch.bfloat16,
    idx_dtype=torch.int32,
    shuffle_slots=False,
    seed=0,
):
    device = "cuda"
    dtype = torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(seed)
    prefix_lens_t = torch.tensor(prefix_lens, dtype=torch.int64, device=device)
    total_prefix = sum(prefix_lens)
    batch_size = len(prefix_lens)

    q = torch.randn(
        (batch_size * l_ext, h_q, head_dim),
        dtype=dtype,
        device=device,
        generator=generator,
    )
    k = torch.randn(
        (batch_size * l_ext, h_kv, head_dim),
        dtype=dtype,
        device=device,
        generator=generator,
    )
    v = torch.randn(
        (batch_size * l_ext, h_kv, v_head_dim),
        dtype=dtype,
        device=device,
        generator=generator,
    )
    pool_rows = (
        max(total_prefix + 64, 4096) if shuffle_slots else max(1, total_prefix) + 8
    )
    k_buffer = (
        torch.randn(
            (pool_rows, h_kv, head_dim),
            dtype=dtype,
            device=device,
            generator=generator,
        )
        * 0.5
    ).to(cache_dtype)
    v_buffer = (
        torch.randn(
            (pool_rows, h_kv, v_head_dim),
            dtype=dtype,
            device=device,
            generator=generator,
        )
        * 0.5
    ).to(cache_dtype)

    qo_indptr = torch.arange(
        0, (batch_size + 1) * l_ext, l_ext, dtype=idx_dtype, device=device
    )
    kv_indptr = torch.zeros(batch_size + 1, dtype=idx_dtype, device=device)
    kv_indptr[1:] = torch.cumsum(prefix_lens_t, dim=0).to(idx_dtype)
    if shuffle_slots:
        kv_indices = torch.randperm(pool_rows, device=device, generator=generator)[
            : max(total_prefix, 1)
        ].to(idx_dtype)
    else:
        kv_indices = torch.arange(total_prefix, dtype=idx_dtype, device=device)
    return q, k, v, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices


def run_extend_attention_reference(
    q,
    k,
    v,
    kb,
    vb,
    qo,
    kvp,
    kvi,
    *,
    l_ext: int,
    sm_scale: float,
    v_scale: float = 1.0,
    swa: int = -1,
    is_causal: bool = True,
    bf16_dot: bool = True,
):
    ref = torch.empty_like(q)
    extend_attention_fwd(
        q,
        k,
        v,
        ref,
        kb,
        vb,
        qo,
        kvp,
        kvi,
        None,
        is_causal,
        None,
        l_ext,
        1.0,
        v_scale,
        sm_scale=sm_scale,
        sliding_window_size=swa,
        bf16_dot=bf16_dot,
    )
    return ref


def run_verify_gqa_window_hip(
    q,
    k,
    v,
    kb,
    vb,
    qo,
    kvp,
    kvi,
    *,
    l_ext: int,
    sm_scale: float,
    k_scale=1.0,
    v_scale=1.0,
    swa: int = -1,
    is_causal: bool = True,
    custom_mask=None,
    bf16_dot: bool = True,
    out: torch.Tensor | None = None,
    runner_cache: dict | None = None,
    **kwargs,
):
    """Returns (ran, out); out defaults to a NaN-poisoned tensor shaped like q."""
    if out is None:
        out = torch.full_like(q, float("nan"))
    ran = verify_gqa_window_hip_fwd(
        q,
        k,
        v,
        out,
        kb,
        vb,
        qo,
        kvp,
        kvi,
        custom_mask,
        is_causal,
        None,
        l_ext,
        k_scale,
        v_scale,
        sm_scale=sm_scale,
        sliding_window_size=swa,
        allow_sliding_window=swa > 0,
        bf16_dot=bf16_dot,
        runner_cache=runner_cache,
        **kwargs,
    )
    return ran, out
