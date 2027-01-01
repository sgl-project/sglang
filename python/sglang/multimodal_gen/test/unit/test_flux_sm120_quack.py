# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SM120 CuTe-DSL (quack) persistent BF16 GEMM & Linear+GELU(tanh) in FLUX.1."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.linear import ColumnParallelLinear
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits import flux_sm120_quack as sm120_quack
from sglang.multimodal_gen.runtime.models.dits.flux import (
    FluxSingleTransformerBlock,
    FluxTransformerBlock,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs, set_global_server_args

pytestmark = [
    pytest.mark.usefixtures("single_process_model_parallel"),
    pytest.mark.skipif(
        not (
            torch.cuda.is_available()
            and torch.version.hip is None
            and sm120_quack.is_sm120_quack_supported(0)
        ),
        reason="Requires NVIDIA Blackwell SM120 (188 SMs) with quack",
    ),
]


def _req(quality: str):
    return SimpleNamespace(sampling_params=SimpleNamespace(quality=quality))


def _init_weights(module: nn.Module, seed: int = 17) -> None:
    torch.manual_seed(seed)
    for name, param in module.named_parameters():
        if "norm" in name and param.ndim == 1:
            nn.init.ones_(param)
        elif param.ndim >= 2:
            nn.init.normal_(param, std=0.02)
        else:
            nn.init.normal_(param, std=0.01)


@torch.inference_mode()
@pytest.mark.parametrize("m,n,k", [(1024, 3072, 3072), (4096, 3072, 12288)])
def test_sm120_quack_linear_fp64_parity_and_exact_fallback(m: int, n: int, k: int):
    torch.manual_seed(42)
    layer = nn.Linear(k, n, bias=True, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(1, m, k, device="cuda", dtype=torch.bfloat16)

    with set_forward_context(None, None, _req("lossless")):
        out_quack = sm120_quack.try_sm120_quack_linear(layer, x)
        assert out_quack is not None

        # CUDA graph capture + replay parity (already warmed above)
        out_buf = torch.empty_like(out_quack)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_buf.copy_(sm120_quack.try_sm120_quack_linear(layer, x))
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_buf, out_quack)

    # Pure FP64 oracle parity: quack error must be comparable to cuBLAS BF16.
    oracle = F.linear(x.double(), layer.weight.double(), layer.bias.double())
    ref_bf16 = F.linear(x, layer.weight, layer.bias)
    rms_ref = (ref_bf16.double() - oracle).pow(2).mean().sqrt().item()
    rms_q = (out_quack.double() - oracle).pow(2).mean().sqrt().item()
    assert rms_q <= rms_ref * 1.15 + 1e-4

    # quality="exact" must bypass quack completely.
    with set_forward_context(None, None, _req("exact")):
        assert sm120_quack.try_sm120_quack_linear(layer, x) is None


@torch.inference_mode()
@pytest.mark.parametrize("m", [512, 4096])
def test_sm120_quack_linear_gelu_tanh_fp64_parity_and_exact_fallback(m: int):
    torch.manual_seed(99)
    layer = (
        ColumnParallelLinear(3072, 12288, bias=True, gather_output=True)
        .cuda()
        .bfloat16()
    )
    _init_weights(layer, seed=99)
    x = torch.randn(1, m, 3072, device="cuda", dtype=torch.bfloat16)

    with set_forward_context(None, None, _req("lossless")):
        out_quack = sm120_quack.try_sm120_quack_linear_gelu_tanh(layer, x)
        assert out_quack is not None

        # CUDA graph capture + replay parity
        out_buf = torch.empty_like(out_quack)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_buf.copy_(sm120_quack.try_sm120_quack_linear_gelu_tanh(layer, x))
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_buf, out_quack)

    oracle = F.gelu(
        F.linear(x.double(), layer.weight.double(), layer.bias.double()),
        approximate="tanh",
    )
    ref_bf16 = F.gelu(F.linear(x, layer.weight, layer.bias), approximate="tanh")
    rms_ref = (ref_bf16.double() - oracle).pow(2).mean().sqrt().item()
    rms_q = (out_quack.double() - oracle).pow(2).mean().sqrt().item()
    assert rms_q <= rms_ref * 1.15 + 1e-4

    with set_forward_context(None, None, _req("exact")):
        assert sm120_quack.try_sm120_quack_linear_gelu_tanh(layer, x) is None


@torch.inference_mode()
def test_sm120_quack_guards_and_flux_block_parity(monkeypatch):
    set_global_server_args(
        ServerArgs(model_path="black-forest-labs/FLUX.1-dev", num_gpus=1)
    )
    layer = nn.Linear(3072, 3072, bias=True, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(1, 1024, 3072, device="cuda", dtype=torch.bfloat16)

    with set_forward_context(None, None, _req("lossless")):
        # Hook guard
        h = layer.register_forward_pre_hook(lambda *_: None)
        try:
            assert sm120_quack.try_sm120_quack_linear(layer, x) is None
        finally:
            h.remove()

        # Ineligible M guard (M=512 on (3072, 3072))
        assert (
            sm120_quack.try_sm120_quack_linear(layer, x[:, :512].contiguous()) is None
        )

        # Non-SM120 guard
        monkeypatch.setattr(sm120_quack, "is_sm120_quack_supported", lambda _i: False)
        assert sm120_quack.try_sm120_quack_linear(layer, x) is None
        monkeypatch.undo()

    # Double + Single block forward parity vs exact reference (M_img=1024, M_txt=512)
    dbl = FluxTransformerBlock(3072, 24, 128).cuda().bfloat16().eval()
    sgl = FluxSingleTransformerBlock(3072, 24, 128).cuda().bfloat16().eval()
    _init_weights(dbl, seed=1)
    _init_weights(sgl, seed=2)

    img = torch.randn(1, 1024, 3072, device="cuda", dtype=torch.bfloat16)
    txt = torch.randn(1, 512, 3072, device="cuda", dtype=torch.bfloat16)
    temb = torch.randn(1, 3072, device="cuda", dtype=torch.bfloat16)

    with set_forward_context(None, None, _req("exact")):
        txt_ref, img_ref = dbl(img, txt, temb)
        txt_s_ref, img_s_ref = sgl(img_ref, txt_ref, temb)

    with set_forward_context(None, None, _req("lossless")):
        txt_q, img_q = dbl(img, txt, temb)
        txt_s_q, img_s_q = sgl(img_q, txt_q, temb)

    # Verify against pure IEEE FP32 oracle (output magnitude ~40 => 1 BF16 ULP ~0.25)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        dbl_fp32 = FluxTransformerBlock(3072, 24, 128).cuda().float().eval()
        dbl_fp32.load_state_dict({k: v.float() for k, v in dbl.state_dict().items()})
        sgl_fp32 = FluxSingleTransformerBlock(3072, 24, 128).cuda().float().eval()
        sgl_fp32.load_state_dict({k: v.float() for k, v in sgl.state_dict().items()})
        with set_forward_context(None, None, _req("exact")):
            txt_o, img_o = dbl_fp32(img.float(), txt.float(), temb.float())
            txt_s_o, img_s_o = sgl_fp32(img_o, txt_o, temb.float())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    for ref_t, q_t, ora_t in (
        (img_ref, img_q, img_o),
        (txt_ref, txt_q, txt_o),
        (img_s_ref, img_s_q, img_s_o),
        (txt_s_ref, txt_s_q, txt_s_o),
    ):
        rms_ref = (ref_t.double() - ora_t.double()).pow(2).mean().sqrt().item()
        rms_q = (q_t.double() - ora_t.double()).pow(2).mean().sqrt().item()
        cos = F.cosine_similarity(
            ref_t.float().flatten(), q_t.float().flatten(), dim=0
        ).item()
        assert rms_q <= rms_ref * 1.05 + 1e-4
        assert cos > 0.9999
