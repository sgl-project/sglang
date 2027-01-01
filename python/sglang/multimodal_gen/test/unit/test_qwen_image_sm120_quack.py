# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SM120 CuTe-DSL (quack) BF16 GEMM and Linear+GELU(tanh) fast paths
in QwenImageTransformer2DModel."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.linear import ColumnParallelLinear
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits import qwen_image_sm120_quack as qsm120
from sglang.multimodal_gen.runtime.models.dits.qwen_image import QwenImageFeedForward
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.usefixtures("single_process_model_parallel"),
]


def _has_sm120_quack() -> bool:
    return torch.cuda.is_available() and qsm120.is_sm120_quack_supported(0)


def _init_module_weights(mod: nn.Module, std: float = 0.02) -> None:
    with torch.no_grad():
        for p in mod.parameters():
            nn.init.normal_(p, mean=0.0, std=std)


class _DummyLoRAWrapper(nn.Module):
    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.weight = base.weight
        self.bias = base.bias
        self.quant_method = base.quant_method

    def forward(self, x: torch.Tensor):
        return self.base(x)


def test_eligibility_predicates():
    # (3072, 3072): Q/K/V and to_out
    assert qsm120._sm120_quack_linear_eligible(4096, 3072, 3072)
    assert qsm120._sm120_quack_linear_eligible(6032, 3072, 3072)
    assert qsm120._sm120_quack_linear_eligible(6889, 3072, 3072)
    assert qsm120._sm120_quack_linear_eligible(16384, 3072, 3072)
    assert not qsm120._sm120_quack_linear_eligible(64, 3072, 3072)
    assert not qsm120._sm120_quack_linear_eligible(9216, 3072, 3072)

    # (3072, 12288): MLP down
    assert qsm120._sm120_quack_linear_eligible(1024, 3072, 12288)
    assert qsm120._sm120_quack_linear_eligible(4096, 3072, 12288)
    assert qsm120._sm120_quack_linear_eligible(6032, 3072, 12288)
    assert qsm120._sm120_quack_linear_eligible(16384, 3072, 12288)
    assert not qsm120._sm120_quack_linear_eligible(6889, 3072, 12288)

    # (12288, 3072): MLP up + GELU(tanh)
    assert qsm120._sm120_quack_gelu_eligible(64, 12288, 3072)
    assert qsm120._sm120_quack_gelu_eligible(512, 12288, 3072)
    assert qsm120._sm120_quack_gelu_eligible(4096, 12288, 3072)
    assert qsm120._sm120_quack_gelu_eligible(9216, 12288, 3072)
    assert qsm120._sm120_quack_gelu_eligible(16384, 12288, 3072)
    assert not qsm120._sm120_quack_gelu_eligible(128, 12288, 3072)
    assert not qsm120._sm120_quack_gelu_eligible(6889, 12288, 3072)


def test_guards_reject_lora_exact_and_bad_operands():
    layer = ColumnParallelLinear(3072, 3072, bias=True, gather_output=False).to(
        device="cuda", dtype=torch.bfloat16
    )
    _init_module_weights(layer)
    x = torch.randn(1, 4096, 3072, device="cuda", dtype=torch.bfloat16)

    # LoRA wrapper must be rejected cleanly
    lora = _DummyLoRAWrapper(layer)
    batch_lossless = Req(prompt="t", quality="lossless")
    with torch.no_grad(), set_forward_context(0, None, batch_lossless):
        assert qsm120.try_sm120_quack_linear(lora, x) is None

    # quality=exact must disable fast path
    batch_exact = Req(prompt="t", quality="exact")
    with torch.no_grad(), set_forward_context(0, None, batch_exact):
        assert qsm120.try_sm120_quack_linear(layer, x) is None

    # FP16 and non-contiguous inputs must be rejected
    with torch.no_grad(), set_forward_context(0, None, batch_lossless):
        assert qsm120.try_sm120_quack_linear(layer, x.half()) is None
        assert qsm120.try_sm120_quack_linear(layer, x.transpose(1, 2)) is None

    # Grad-enabled input requiring grad must be rejected
    x_grad = x.detach().clone().requires_grad_(True)
    with torch.enable_grad(), set_forward_context(0, None, batch_lossless):
        assert qsm120.try_sm120_quack_linear(layer, x_grad) is None


@pytest.mark.skipif(not _has_sm120_quack(), reason="SM120 (188 SMs) + quack required")
def test_sm120_quack_linear_and_out_buffer_fp64_oracle():
    torch.manual_seed(0)
    layer = ColumnParallelLinear(3072, 3072, bias=True, gather_output=False).to(
        device="cuda", dtype=torch.bfloat16
    )
    _init_module_weights(layer)
    x = torch.randn(1, 4096, 3072, device="cuda", dtype=torch.bfloat16) * 0.5
    ref64 = F.linear(x.double(), layer.weight.double(), layer.bias.double())
    ref_cu, _ = layer(x)

    batch = Req(prompt="t", quality="lossless")
    with torch.no_grad(), set_forward_context(0, None, batch):
        got = qsm120.try_sm120_quack_linear(layer, x)
        assert got is not None and got.shape == x.shape and got.dtype == torch.bfloat16

        out_buf = torch.empty_like(x)
        got_inplace = qsm120.try_sm120_quack_linear(layer, x, out=out_buf)
        assert got_inplace is not None
        assert got_inplace.data_ptr() == out_buf.data_ptr()
        assert torch.equal(got, got_inplace)

    rms_cu = (ref_cu.double() - ref64).pow(2).mean().sqrt().item()
    rms_q = (got.double() - ref64).pow(2).mean().sqrt().item()
    assert rms_q <= rms_cu * 1.05 + 1e-6


@pytest.mark.skipif(not _has_sm120_quack(), reason="SM120 (188 SMs) + quack required")
@pytest.mark.parametrize("seq_len", [64, 4096])
def test_sm120_quack_gelu_and_feedforward_fp64_oracle(seq_len: int):
    torch.manual_seed(seq_len)
    ff = QwenImageFeedForward(3072, 3072).to(device="cuda", dtype=torch.bfloat16)
    _init_module_weights(ff)
    x = torch.randn(1, seq_len, 3072, device="cuda", dtype=torch.bfloat16) * 0.25

    w1, b1 = ff.net[0].proj.weight.double(), ff.net[0].proj.bias.double()
    w2, b2 = ff.net[2].weight.double(), ff.net[2].bias.double()
    ref64_up = F.gelu(F.linear(x.double(), w1, b1), approximate="tanh")
    ref64_ff = F.linear(ref64_up, w2, b2)

    batch_exact = Req(prompt="t", quality="exact")
    batch_lossless = Req(prompt="t", quality="lossless")
    with torch.no_grad():
        with set_forward_context(0, None, batch_exact):
            out_exact = ff(x)
            up_exact = ff.net[0](x)
        with set_forward_context(0, None, batch_lossless):
            out_lossless = ff(x)
            up_lossless = ff.net[0](x)
            direct_up = qsm120.try_sm120_quack_linear_gelu_tanh(ff.net[0].proj, x)
            assert direct_up is not None
            assert torch.equal(direct_up, up_lossless)

    rms_up_exact = (up_exact.double() - ref64_up).pow(2).mean().sqrt().item()
    rms_up_fast = (up_lossless.double() - ref64_up).pow(2).mean().sqrt().item()
    assert rms_up_fast <= rms_up_exact * 1.05 + 1e-6

    rms_ff_exact = (out_exact.double() - ref64_ff).pow(2).mean().sqrt().item()
    rms_ff_fast = (out_lossless.double() - ref64_ff).pow(2).mean().sqrt().item()
    assert rms_ff_fast <= rms_ff_exact * 1.05 + 1e-6


@pytest.mark.skipif(not _has_sm120_quack(), reason="SM120 (188 SMs) + quack required")
def test_sm120_quack_qkv_and_cold_capture_guard():
    torch.manual_seed(7)
    to_q = ColumnParallelLinear(3072, 3072, bias=True, gather_output=False).to(
        device="cuda", dtype=torch.bfloat16
    )
    to_k = ColumnParallelLinear(3072, 3072, bias=True, gather_output=False).to(
        device="cuda", dtype=torch.bfloat16
    )
    to_v = ColumnParallelLinear(3072, 3072, bias=True, gather_output=False).to(
        device="cuda", dtype=torch.bfloat16
    )
    for layer in (to_q, to_k, to_v):
        _init_module_weights(layer)
    x = torch.randn(1, 4096, 3072, device="cuda", dtype=torch.bfloat16) * 0.5
    batch = Req(prompt="t", quality="lossless")
    with torch.no_grad(), set_forward_context(0, None, batch):
        res = qsm120.try_sm120_quack_qkv(to_q, to_k, to_v, x)
        assert res is not None and len(res) == 3
        for t in res:
            assert t.shape == x.shape and t.is_contiguous()

        assert (
            qsm120.try_sm120_quack_qkv(to_q, _DummyLoRAWrapper(to_k), to_v, x) is None
        )

    # Cold stream capture must refuse to JIT-compile during capture
    key = ("linear", 0, 1024, 3072, 3072, True)
    qsm120._SM120_QUACK_WARMED.discard(key)
    x_cold = torch.randn(1, 1024, 3072, device="cuda", dtype=torch.bfloat16)
    g = torch.cuda.CUDAGraph()
    with torch.no_grad(), set_forward_context(0, None, batch):
        with torch.cuda.graph(g):
            cold_out = qsm120.try_sm120_quack_linear(to_q, x_cold)
        assert cold_out is None
        assert key not in qsm120._SM120_QUACK_WARMED
