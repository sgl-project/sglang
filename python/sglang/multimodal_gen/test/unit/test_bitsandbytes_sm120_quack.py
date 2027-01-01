# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.quantization import (
    bitsandbytes_sm120_quack as bq,
)
from sglang.multimodal_gen.runtime.layers.quantization.bitsandbytes import (
    BitsAndBytesLinearMethod,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context


def _is_sm120_188sm() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    p = torch.cuda.get_device_properties(0)
    return (p.major, p.minor) == (12, 0) and p.multi_processor_count == 188


_NEED_SM120 = pytest.mark.skipif(
    not _is_sm120_188sm(), reason="requires SM120 188-SM CUDA GPU"
)


def _batch(quality: str):
    return SimpleNamespace(sampling_params=SimpleNamespace(quality=quality))


def _make_bnb_nf4_module(
    n: int,
    k: int,
    *,
    nested: bool = False,
    src_dtype: torch.dtype = torch.bfloat16,
    bias: bool = False,
    seed: int = 0,
):
    from bitsandbytes.functional import quantize_4bit

    g = torch.Generator(device="cuda").manual_seed(seed)
    w_ref = torch.randn((n, k), generator=g, device="cuda", dtype=src_dtype) * 0.02
    qw, qs = quantize_4bit(
        w_ref, blocksize=64, compress_statistics=nested, quant_type="nf4"
    )
    mod = nn.Module()
    mod.quant_method = object.__new__(BitsAndBytesLinearMethod)
    mod.tp_size = 1
    mod.bias = (
        nn.Parameter(
            torch.zeros(n, device="cuda", dtype=torch.bfloat16), requires_grad=False
        )
        if bias
        else None
    )
    param = nn.Parameter(qw, requires_grad=False)
    param.bnb_quant_state = {0: qs}
    param.bnb_shard_offsets = torch.tensor([0, param.numel()])
    mod.weight = param
    return mod, qw, qs


def test_sm120_bnb_quack_dispatch_predicates():
    assert bq._should_use_sm120_bnb_quack_linear("qkv", 4160, 13824, 4608)
    assert bq._should_use_sm120_bnb_quack_linear("qkv", 9280, 13824, 4608)
    assert bq._should_use_sm120_bnb_quack_linear("o", 4160, 4608, 4608)
    assert not bq._should_use_sm120_bnb_quack_linear("o", 9280, 4608, 4608)
    assert bq._should_use_sm120_bnb_quack_linear("w2", 4160, 4608, 12288)
    assert not bq._should_use_sm120_bnb_quack_linear("w2", 9280, 4608, 12288)
    assert not bq._should_use_sm120_bnb_quack_linear("other", 4160, 4608, 4608)


@_NEED_SM120
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("src_dtype", [torch.bfloat16, torch.float32])
def test_sm120_bnb_quack_swiglu_accuracy_and_zero_weight_vram_growth(nested, src_dtype):
    bnb = pytest.importorskip("bitsandbytes")
    if not bq.is_sm120_bnb_quack_supported(torch.device("cuda:0")):
        pytest.skip("requires quack + bitsandbytes on SM120")

    m, k, h = 256, 256, 512
    w1_mod, qw1, qs1 = _make_bnb_nf4_module(
        h, k, nested=nested, src_dtype=src_dtype, seed=1
    )
    w3_mod, qw3, qs3 = _make_bnb_nf4_module(
        h, k, nested=nested, src_dtype=src_dtype, seed=2
    )
    x = torch.randn((1, m, k), device="cuda", dtype=torch.bfloat16) * 0.5

    ref = (
        F.silu(bnb.matmul_4bit(x.view(m, k), qw1.t(), qs1))
        * bnb.matmul_4bit(x.view(m, k), qw3.t(), qs3)
    ).view(1, m, h)

    w1_ptr = w1_mod.weight.data_ptr()
    w3_ptr = w3_mod.weight.data_ptr()
    with set_forward_context(
        0, None, forward_batch=_batch("lossless"), quality="lossless"
    ):
        out = bq.try_sm120_bnb_quack_swiglu(w1_mod, w3_mod, x)
    assert out is not None
    assert out.shape == ref.shape
    assert out.dtype == torch.bfloat16
    # Weights must remain untouched 4-bit uint8 tensors in place.
    assert w1_mod.weight.dtype == torch.uint8 and w1_mod.weight.data_ptr() == w1_ptr
    assert w3_mod.weight.dtype == torch.uint8 and w3_mod.weight.data_ptr() == w3_ptr
    diff = (out.float() - ref.float()).abs()
    assert diff.mean().item() < 1e-3
    assert diff.max().item() < 5e-2

    # quality="exact" must bypass cleanly.
    with set_forward_context(0, None, forward_batch=_batch("exact"), quality="exact"):
        assert bq.try_sm120_bnb_quack_swiglu(w1_mod, w3_mod, x) is None


@_NEED_SM120
def test_sm120_bnb_quack_linear_and_cuda_graph_replay():
    bnb = pytest.importorskip("bitsandbytes")
    if not bq.is_sm120_bnb_quack_supported(torch.device("cuda:0")):
        pytest.skip("requires quack + bitsandbytes on SM120")

    m, n, k = 4160, 4608, 4608
    o_mod, qw, qs = _make_bnb_nf4_module(
        n, k, nested=False, src_dtype=torch.float32, seed=3
    )
    x = torch.randn((1, m, k), device="cuda", dtype=torch.bfloat16) * 0.25

    ref = bnb.matmul_4bit(x.view(m, k), qw.t(), qs).view(1, m, n)
    with set_forward_context(
        0, None, forward_batch=_batch("lossless"), quality="lossless"
    ):
        eager = bq.try_sm120_bnb_quack_linear(o_mod, x, "o")
    assert eager is not None
    diff = (eager.float() - ref.float()).abs()
    assert diff.mean().item() < 2e-3
    assert diff.max().item() < 5e-2

    # Warmed shape captures and replays bit-identically inside a CUDA graph.
    static_x = x.clone()
    g = torch.cuda.CUDAGraph()
    with set_forward_context(
        0, None, forward_batch=_batch("lossless"), quality="lossless"
    ):
        with torch.cuda.graph(g):
            static_out = bq.try_sm120_bnb_quack_linear(o_mod, static_x, "o")
    assert static_out is not None
    static_out.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(static_out, eager)

    # Cold uncached shape during active capture must safely bypass (return None).
    bq._WARMED_SHAPES.discard(("swiglu", 512, 1024, 256))
    w1_cold, _, _ = _make_bnb_nf4_module(512, 256, seed=4)
    w3_cold, _, _ = _make_bnb_nf4_module(512, 256, seed=5)
    x_cold = torch.randn((1, 512, 256), device="cuda", dtype=torch.bfloat16)
    g_cold = torch.cuda.CUDAGraph()
    with set_forward_context(
        0, None, forward_batch=_batch("lossless"), quality="lossless"
    ):
        with torch.cuda.graph(g_cold):
            cold_out = bq.try_sm120_bnb_quack_swiglu(w1_cold, w3_cold, x_cold)
    assert cold_out is None

    # Biased layer must bypass cleanly.
    biased_mod, _, _ = _make_bnb_nf4_module(n, k, bias=True, seed=6)
    with set_forward_context(
        0, None, forward_batch=_batch("lossless"), quality="lossless"
    ):
        assert bq.try_sm120_bnb_quack_linear(biased_mod, x, "o") is None
