# SPDX-License-Identifier: Apache-2.0
"""Parity, row independence, and CUDA graph tests for the SM120 PDL GEMV."""

import sys

import pytest
import torch

from sglang.kernels.ops.gemm.sm120_pdl_gemv import sm120_pdl_gemv, use_sm120_pdl_gemv
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

if not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)):
    pytest.skip("SM120 required", allow_module_level=True)


# Qwen4 decode shapes: GDN in_proj, out_proj, attention qkv, router, shared expert.
@pytest.mark.parametrize(
    "n,k", [(12352, 2048), (2048, 4096), (9216, 2048), (256, 2048), (2048, 512)]
)
@pytest.mark.parametrize("rows", [1, 4, 8, 9, 16])
@torch.inference_mode()
def test_pdl_gemv_parity_and_row_independence(n: int, k: int, rows: int):
    gen = torch.Generator(device="cuda").manual_seed(n + k + rows)
    x = torch.randn((rows, k), dtype=torch.bfloat16, device="cuda", generator=gen)
    w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda", generator=gen) / k**0.5
    assert use_sm120_pdl_gemv(x, w)

    out = sm120_pdl_gemv(x, w)
    ref = (x.float() @ w.float().T).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=1.6e-2)

    # A row's result must not depend on the batch it rides in.
    alone = sm120_pdl_gemv(x[:1].contiguous(), w)
    assert torch.equal(out[0], alone[0])
    assert torch.equal(sm120_pdl_gemv(x, w), out)


@torch.inference_mode()
def test_pdl_gemv_rejects_unsupported_operands():
    x = torch.randn((4, 2048), dtype=torch.bfloat16, device="cuda")
    w = torch.randn((2048, 2048), dtype=torch.bfloat16, device="cuda")
    assert not use_sm120_pdl_gemv(
        torch.randn((17, 2048), dtype=torch.bfloat16, device="cuda"), w
    )
    assert not use_sm120_pdl_gemv(
        x, w, bias=torch.zeros(2048, dtype=torch.bfloat16, device="cuda")
    )
    assert not use_sm120_pdl_gemv(x[:, :1536].contiguous(), w[:, :1536].contiguous())


@pytest.mark.parametrize("rows", [1, 8, 16])
@torch.inference_mode()
def test_pdl_gemv_cuda_graph(rows: int):
    x = torch.randn((rows, 2048), dtype=torch.bfloat16, device="cuda")
    w = torch.randn((12352, 2048), dtype=torch.bfloat16, device="cuda") / 45.0
    expected = sm120_pdl_gemv(x, w)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured = sm120_pdl_gemv(x, w)
    g.replay()
    assert torch.equal(captured, expected)


@torch.inference_mode()
def test_dispatch_is_qwen_and_not_router(monkeypatch):
    from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
    from sglang.srt.layers.quantization import unquant

    router = torch.nn.Module()
    router.is_moe_router = True

    def eligible(rows, k=2048, layer=None):
        x = torch.randn((rows, k), dtype=torch.bfloat16, device="cuda")
        w = torch.randn((2048, k), dtype=torch.bfloat16, device="cuda")
        return unquant._sm120_pdl_gemv_eligible(x, w, layer=layer)

    # NEXTN with 4 draft tokens: four requests verify 16 rows.
    monkeypatch.setattr(unquant, "_sm120_qwen_request_rows", 4)
    assert eligible(1) and eligible(16)
    assert not eligible(17)
    # Inputs wider than 2048 stop at one request's rows.
    assert eligible(4, k=4096) and not eligible(8, k=4096)
    assert not eligible(4, layer=router) and not eligible(16, layer=router)
    with set_batch_invariant_mode(True):
        assert not eligible(4)

    # Off for non-Qwen models.
    monkeypatch.setattr(unquant, "_sm120_qwen_request_rows", 0)
    assert not eligible(1)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
