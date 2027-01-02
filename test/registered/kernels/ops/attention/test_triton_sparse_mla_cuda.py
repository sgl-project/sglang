# SPDX-License-Identifier: Apache-2.0
"""Shared-memory BLOCK_K sizing and CUDA execution tests for Triton sparse MLA."""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops.attention.dsa.triton_sparse_mla import (
    _block_k_for_shared_memory,
    triton_sparse_mla_fwd,
)
from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import (
    triton_sparse_mla_decode_splitk,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")

D_V = 512
D_TAIL = 64
D_QK = D_V + D_TAIL
FP8_DS_MLA_BYTES = 656
MXFP4_MLA_BYTES = 400


@pytest.mark.parametrize(
    (
        "kv_dim",
        "elem_size",
        "smem",
        "d_qk",
        "use_fp8_dot",
        "is_cuda_backend",
        "expected",
    ),
    [
        # ROCm gfx942 (64 KiB): raw FP8 keeps 64, BF16/scaled-FP8/MXFP4 step down to 32.
        (D_QK, 1, 65536, D_QK, True, False, 64),
        (D_QK, 2, 65536, D_QK, False, False, 32),
        (FP8_DS_MLA_BYTES, 1, 65536, D_QK, False, False, 32),
        (MXFP4_MLA_BYTES, 1, 65536, D_QK, False, False, 32),
        # NVIDIA SM86/SM89/SM120/SM121 (99 KiB = 101,376 B): raw FP8 dot keeps 64,
        # while BF16-dot paths (~110,336 B at BLOCK_K=64) step down to 32 (~64 KiB).
        (D_QK, 1, 101376, D_QK, True, True, 64),
        (D_QK, 2, 101376, D_QK, False, True, 32),
        (FP8_DS_MLA_BYTES, 1, 101376, D_QK, False, True, 32),
        (MXFP4_MLA_BYTES, 1, 101376, D_QK, False, True, 32),
        # NVIDIA SM80 (163 KiB) & SM90/SM100 (227 KiB): all paths retain BLOCK_K=64.
        (FP8_DS_MLA_BYTES, 1, 166912, D_QK, False, True, 64),
        (FP8_DS_MLA_BYTES, 1, 232448, D_QK, False, True, 64),
        (D_QK, 2, 232448, D_QK, False, True, 64),
        # Unknown shared memory limit fails closed to 32 for BF16-dot paths.
        (FP8_DS_MLA_BYTES, 1, None, D_QK, False, True, 32),
        (D_QK, 1, None, D_QK, True, True, 64),
    ],
)
def test_block_k_for_shared_memory_matrix(
    kv_dim,
    elem_size,
    smem,
    d_qk,
    use_fp8_dot,
    is_cuda_backend,
    expected,
):
    assert (
        _block_k_for_shared_memory(
            kv_dim,
            elem_size,
            smem,
            d_qk=d_qk,
            use_fp8_dot=use_fp8_dot,
            is_cuda_backend=is_cuda_backend,
        )
        == expected
    )


def _make_fp8_ds_mla_pool(num_pages: int, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    nope_f32 = torch.randn(num_pages, 4, 128, device="cuda", generator=gen) * 0.5
    scales = (nope_f32.abs().amax(dim=-1) / 448.0).clamp_min(1e-6).to(torch.float32)
    nope_fp8 = (
        (nope_f32 / scales.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    )
    rope_bf16 = (torch.randn(num_pages, D_TAIL, device="cuda", generator=gen) * 0.5).to(
        torch.bfloat16
    )

    raw = torch.empty(num_pages, 1, FP8_DS_MLA_BYTES, dtype=torch.uint8, device="cuda")
    raw[:, 0, :D_V] = nope_fp8.reshape(num_pages, D_V).view(torch.uint8)
    raw[:, 0, D_V : D_V + 16] = scales.view(torch.uint8).reshape(num_pages, 16)
    raw[:, 0, D_V + 16 :] = rope_bf16.view(torch.uint8).reshape(num_pages, D_TAIL * 2)

    dequant_nope = (nope_fp8.float() * scales.unsqueeze(-1)).reshape(num_pages, D_V)
    dequant_kv = torch.cat([dequant_nope, rope_bf16.float()], dim=-1)
    return raw.view(torch.float8_e4m3fn), dequant_kv, gen


def _reference_sparse_mla(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    dequant_kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
) -> torch.Tensor:
    q = torch.cat([q_nope.float(), q_rope.float()], dim=-1)
    seq, heads, _ = q.shape
    out = torch.zeros(seq, heads, D_V, dtype=torch.float32, device=q.device)
    idx_2d = indices.squeeze(1)
    for t in range(seq):
        valid = idx_2d[t]
        valid = valid[valid >= 0]
        if valid.numel() == 0:
            continue
        k = dequant_kv[valid]
        scores = (q[t] @ k.T) * sm_scale
        if attn_sink is not None:
            m = torch.maximum(scores.amax(dim=-1, keepdim=True), attn_sink[:, None])
            p_num = torch.exp(scores - m)
            denom = p_num.sum(dim=-1, keepdim=True) + torch.exp(attn_sink[:, None] - m)
            p = p_num / denom
        else:
            p = torch.softmax(scores, dim=-1)
        out[t] = p @ k[:, :D_V]
    return out.to(torch.bfloat16)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA required",
)
@pytest.mark.parametrize("heads", [6, 16])
@pytest.mark.parametrize("kv_splits", [1, 8])
def test_cuda_fp8_ds_mla_decode_splitk_fits_smem_and_matches_ref(heads, kv_splits):
    num_pages, bs, topk = 512, 4, 256
    kv, dequant_kv, gen = _make_fp8_ds_mla_pool(num_pages, seed=10 + heads + kv_splits)
    q_nope = torch.randn(
        bs, heads, D_V, device="cuda", generator=gen, dtype=torch.bfloat16
    )
    q_rope = torch.randn(
        bs, heads, D_TAIL, device="cuda", generator=gen, dtype=torch.bfloat16
    )
    indices = torch.full((bs, 1, topk), -1, dtype=torch.int32, device="cuda")
    for row, valid_n in enumerate((256, 140, 31, 0)):
        if valid_n > 0:
            indices[row, 0, :valid_n] = torch.randperm(
                num_pages, device="cuda", generator=gen
            )[:valid_n].to(torch.int32)
    sink = torch.linspace(-1.0, 0.5, heads, dtype=torch.float32, device="cuda")
    sm_scale = D_QK**-0.5

    actual = triton_sparse_mla_decode_splitk(
        q_nope,
        q_rope,
        kv,
        indices,
        sm_scale,
        d_v=D_V,
        kv_splits=kv_splits,
        attn_sink=sink,
    ).squeeze(0)
    expected = _reference_sparse_mla(
        q_nope, q_rope, dequant_kv, indices, sm_scale, attn_sink=sink
    )
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA required",
)
@pytest.mark.parametrize("seq", [8, 192])
def test_cuda_fp8_ds_mla_fwd_fits_smem_and_matches_ref(seq):
    num_pages, heads, topk = 512, 6, 256
    kv, dequant_kv, gen = _make_fp8_ds_mla_pool(num_pages, seed=100 + seq)
    q_nope = torch.randn(
        seq, heads, D_V, device="cuda", generator=gen, dtype=torch.bfloat16
    )
    q_rope = torch.randn(
        seq, heads, D_TAIL, device="cuda", generator=gen, dtype=torch.bfloat16
    )
    indices = torch.empty((seq, 1, topk), dtype=torch.int32, device="cuda")
    for row in range(seq):
        indices[row, 0] = torch.randperm(num_pages, device="cuda", generator=gen)[
            :topk
        ].to(torch.int32)
    sm_scale = D_QK**-0.5

    actual = triton_sparse_mla_fwd(
        q_nope,
        q_rope,
        kv,
        indices,
        sm_scale,
        d_v=D_V,
    ).squeeze(0)
    expected = _reference_sparse_mla(q_nope, q_rope, dequant_kv, indices, sm_scale)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
