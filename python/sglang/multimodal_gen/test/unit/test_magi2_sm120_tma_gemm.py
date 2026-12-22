# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SM120 persistent Triton TMA BF16 GEMM (+ in-register SwiGLU7)."""

import pytest
import torch
from sglang.multimodal_gen.runtime.models.dits.magi2_sm120_tma_gemm import (
    SWIGLU7_ALPHA,
    SWIGLU7_LIMIT,
    is_sm120_tma_gemm_enabled,
    persistent_bf16_linear,
    persistent_bf16_swiglu7_linear,
)


def _is_sm120() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


def test_tma_gemm_env_flag(monkeypatch):
    monkeypatch.delenv("SGLANG_MAGI2_SM120_TMA_GEMM", raising=False)
    assert is_sm120_tma_gemm_enabled() is False
    monkeypatch.setenv("SGLANG_MAGI2_SM120_TMA_GEMM", "1")
    assert is_sm120_tma_gemm_enabled() is True


@pytest.mark.skipif(not _is_sm120(), reason="Requires SM120 GPU")
@pytest.mark.parametrize(
    "rows,k,n",
    [
        (2048, 3072, 3072),
        (2100, 3072, 8192),  # rows % 128 != 0 tail tile
        (512, 3072, 3072),  # fallback rows < 2048
    ],
)
def test_persistent_bf16_linear_and_swiglu7_parity(rows: int, k: int, n: int):
    torch.manual_seed(0)
    device = torch.device("cuda")
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=device) * 0.2
    w = torch.randn((n, k), dtype=torch.bfloat16, device=device) * 0.05
    bias = torch.randn((n,), dtype=torch.bfloat16, device=device) * 0.1
    ref = torch.nn.functional.linear(x, w, bias)
    cand = persistent_bf16_linear(x, w, bias)
    assert (
        torch.nn.functional.cosine_similarity(
            ref.float().reshape(-1), cand.float().reshape(-1), dim=0
        ).item()
        > 0.99995
    )

    # Odd 16-byte alignment slice fallback safety check
    buf = torch.randn((rows * k + 1,), dtype=torch.bfloat16, device=device) * 0.2
    x_unaligned = buf[1:].view(rows, k)
    cand_ua = persistent_bf16_linear(x_unaligned, w)
    ref_ua = torch.nn.functional.linear(x_unaligned, w)
    assert (
        torch.nn.functional.cosine_similarity(
            ref_ua.float().reshape(-1), cand_ua.float().reshape(-1), dim=0
        ).item()
        > 0.99995
    )

    w_up = torch.randn((2 * 1024, k), dtype=torch.bfloat16, device=device) * 0.05
    z = torch.nn.functional.linear(x, w_up).float()
    g = z[:, 0::2].clamp(max=SWIGLU7_LIMIT)
    u = z[:, 1::2].clamp(-SWIGLU7_LIMIT, SWIGLU7_LIMIT)
    ref_s = (g * torch.sigmoid(SWIGLU7_ALPHA * g) * (u + 1.0)).to(torch.bfloat16)
    cand_s = persistent_bf16_swiglu7_linear(x, w_up)
    assert (
        torch.nn.functional.cosine_similarity(
            ref_s.float().reshape(-1), cand_s.float().reshape(-1), dim=0
        ).item()
        > 0.9999
    )


@pytest.mark.skipif(not _is_sm120(), reason="Requires SM120 GPU")
@pytest.mark.parametrize(
    "num_modality,single_mod_id", [(1, False), (3, False), (3, True)]
)
def test_magi2_dense_mlp_forward_tma_parity(
    monkeypatch, num_modality: int, single_mod_id: bool
):
    from sglang.multimodal_gen.configs.models.dits.magi2 import Magi2PreviewArchConfig
    from sglang.multimodal_gen.runtime.models.dits.magi2_preview import Magi2DenseMLP

    torch.manual_seed(0)
    device = torch.device("cuda")
    cfg = Magi2PreviewArchConfig(
        hidden_size=512, dense_intermediate_size=1024, num_modality=num_modality
    )
    mlp = Magi2DenseMLP(cfg).to(device=device, dtype=torch.bfloat16).eval()
    mlp.pre_norm.weight.data.normal_(1.0, 0.1)
    mlp.up_gate_proj.weight.data.normal_(0.0, 0.03)
    mlp.down_proj.weight.data.normal_(0.0, 0.03)
    rows = 2176
    x = torch.randn((rows, 512), dtype=torch.bfloat16, device=device) * 0.2
    if single_mod_id:
        mod_ids = torch.tensor([1], dtype=torch.long, device=device)
    elif num_modality == 1:
        mod_ids = torch.zeros((rows,), dtype=torch.long, device=device)
    else:
        mod_ids = torch.cat(
            [
                torch.zeros((2048,), dtype=torch.long, device=device),
                torch.ones((64,), dtype=torch.long, device=device),
                torch.full((64,), 2, dtype=torch.long, device=device),
            ]
        )

    with torch.inference_mode():
        monkeypatch.setenv("SGLANG_MAGI2_SM120_TMA_GEMM", "0")
        ref = mlp(x, modality_ids=mod_ids)
        monkeypatch.setenv("SGLANG_MAGI2_SM120_TMA_GEMM", "1")
        cand = mlp(x, modality_ids=mod_ids)
    cos = torch.nn.functional.cosine_similarity(
        ref.float().reshape(-1), cand.float().reshape(-1), dim=0
    ).item()
    assert cos > 0.9999, f"Magi2DenseMLP TMA parity cos={cos:.6f}"
