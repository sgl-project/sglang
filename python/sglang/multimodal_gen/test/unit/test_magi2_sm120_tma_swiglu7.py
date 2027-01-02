# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SM120 persistent Triton TMA BF16 contiguous SwiGLU7 GEMM on MAGI-2 Base."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.diffusion import magi2_sm120_tma_swiglu7_linear
from sglang.kernels.ops.diffusion.common.platform import is_cuda_cap
from sglang.multimodal_gen.configs.models.dits.magi2 import Magi2BaseArchConfig
from sglang.multimodal_gen.runtime.managers.forward_context import (
    request_allows,
    set_forward_context,
)
from sglang.multimodal_gen.runtime.models.dits import magi2_base as base_mod
from sglang.multimodal_gen.runtime.models.dits.magi2_base import _Dense
from sglang.multimodal_gen.runtime.models.dits.magi2_moe import (
    SWIGLU7_ALPHA,
    SWIGLU7_LIMIT,
)


def _is_sm120_nvidia() -> bool:
    return torch.cuda.is_available() and is_cuda_cap(12, 0)


def _req(quality: str) -> SimpleNamespace:
    return SimpleNamespace(sampling_params=SimpleNamespace(quality=quality))


@pytest.mark.skipif(not _is_sm120_nvidia(), reason="Requires NVIDIA SM120 GPU")
@pytest.mark.parametrize(
    "rows,k,inter",
    [(2048, 6144, 2048), (2100, 6144, 2048), (512, 6144, 2048)],
)
def test_magi2_sm120_tma_swiglu7_contiguous_parity(rows: int, k: int, inter: int):
    torch.manual_seed(0)
    device = torch.device("cuda")
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=device) * 0.2
    w = torch.randn((2 * inter, k), dtype=torch.bfloat16, device=device) * 0.03
    z = torch.nn.functional.linear(x, w).float()
    g, u = z.chunk(2, dim=-1)
    g = g.clamp(max=SWIGLU7_LIMIT)
    u = u.clamp(-SWIGLU7_LIMIT, SWIGLU7_LIMIT)
    ref = (g * torch.sigmoid(SWIGLU7_ALPHA * g) * (u + 1.0)).to(torch.bfloat16)

    cand = magi2_sm120_tma_swiglu7_linear(
        x, w, alpha=SWIGLU7_ALPHA, limit=SWIGLU7_LIMIT
    )
    cos = torch.nn.functional.cosine_similarity(
        ref.float().reshape(-1), cand.float().reshape(-1), dim=0
    ).item()
    assert cos > 0.9999, f"cos={cos:.6f}"

    # Verify out= slice write
    out_buf = torch.empty((rows, inter), dtype=torch.bfloat16, device=device)
    magi2_sm120_tma_swiglu7_linear(
        x, w, alpha=SWIGLU7_ALPHA, limit=SWIGLU7_LIMIT, out=out_buf
    )
    assert torch.equal(out_buf, cand)


@pytest.mark.skipif(not _is_sm120_nvidia(), reason="Requires NVIDIA SM120 GPU")
@pytest.mark.parametrize(
    "num_modality,single_mod_id,chunk_rows",
    [(1, False, 0), (3, False, 0), (3, True, 0), (3, False, 2048)],
)
def test_magi2_base_dense_forward_tma_chunked_and_quality_gate(
    monkeypatch, num_modality: int, single_mod_id: bool, chunk_rows: int
):
    torch.manual_seed(0)
    device = torch.device("cuda")
    cfg = Magi2BaseArchConfig(hidden_size=512, dense_intermediate_size=1024)
    monkeypatch.setattr(base_mod, "_tp_group", lambda: None)
    dense = _Dense(cfg, modalities=num_modality).to(device=device).eval()
    dense.pre_norm.weight.data.normal_(1.0, 0.1)
    dense.gate_up_proj.to(dtype=torch.bfloat16)
    dense.down_proj.to(dtype=torch.bfloat16)
    dense.gate_up_proj.weight.data.normal_(0.0, 0.03)
    dense.down_proj.weight.data.normal_(0.0, 0.03)
    dense.chunk_rows = chunk_rows

    rows = 2176
    x = torch.randn((rows, 512), dtype=torch.bfloat16, device=device) * 0.2
    if single_mod_id:
        ids = torch.tensor([1], dtype=torch.long, device=device)
    elif num_modality == 1:
        ids = torch.zeros((rows,), dtype=torch.long, device=device)
    else:
        ids = torch.cat(
            [
                torch.zeros((2048,), dtype=torch.long, device=device),
                torch.ones((64,), dtype=torch.long, device=device),
                torch.full((64,), 2, dtype=torch.long, device=device),
            ]
        )

    calls = {"tma": 0}
    orig_fn = base_mod.try_modality_sm120_tma_swiglu7_linear

    def _spy(*args, **kwargs):
        res = orig_fn(*args, **kwargs)
        if res is not None:
            calls["tma"] += 1
        return res

    monkeypatch.setattr(base_mod, "try_modality_sm120_tma_swiglu7_linear", _spy)

    with torch.inference_mode(), set_forward_context(0, None, _req("exact")):
        assert not request_allows("high")
        out_exact = dense(x, ids)
    assert calls["tma"] == 0

    with torch.inference_mode(), set_forward_context(0, None, _req("high")):
        assert request_allows("high")
        out_high = dense(x, ids)
    assert calls["tma"] >= 1
    cos = torch.nn.functional.cosine_similarity(
        out_exact.float().reshape(-1), out_high.float().reshape(-1), dim=0
    ).item()
    assert cos > 0.9999, f"MAGI-2 Base _Dense TMA parity cos={cos:.6f}"
