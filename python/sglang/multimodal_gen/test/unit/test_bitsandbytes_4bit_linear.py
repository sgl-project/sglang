# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.quantization import bitsandbytes as bnb_mod


def _layer(shard_out_dims, in_dim=16):
    rows_per_shard = [(n * in_dim) // 2 for n in shard_out_dims]
    total_rows = sum(rows_per_shard)
    weight = torch.nn.Parameter(
        torch.arange(total_rows, dtype=torch.uint8).view(-1, 1),
        requires_grad=False,
    )
    offsets = [0]
    for r in rows_per_shard:
        offsets.append(offsets[-1] + r)
    weight.bnb_shard_offsets = torch.tensor(offsets, dtype=torch.long)
    weight.bnb_quant_state = {
        i: SimpleNamespace(shape=torch.Size((n, in_dim)))
        for i, n in enumerate(shard_out_dims)
    }
    return SimpleNamespace(weight=weight)


def _reference_apply(layer, x, bias, matmul):
    weight = layer.weight
    offsets = weight.bnb_shard_offsets
    rows = x.reshape(-1, x.shape[-1]).bfloat16()
    parts = [
        matmul(rows, weight[offsets[i] : offsets[i + 1]].t(), state)
        for i, state in weight.bnb_quant_state.items()
    ]
    out = torch.cat(parts, dim=1).to(x.dtype).view(*x.shape[:-1], -1)
    return out if bias is None else out + bias


def _matmul(a, b_t, state):
    width = state.shape[0]
    scale = b_t.float().mean() / 255 + 0.1
    columns = torch.linspace(0.5, 1.5, width, dtype=torch.float32)
    return (a.float()[:, :1] * scale * columns).bfloat16()


@pytest.fixture
def linear():
    matmul = Mock(side_effect=_matmul)
    backend = SimpleNamespace(matmul_4bit=matmul, __version__="0.46.1")
    with patch.dict("sys.modules", bitsandbytes=backend):
        yield bnb_mod.BitsAndBytesLinearMethod(bnb_mod.BitsAndBytesConfig()), matmul


@pytest.mark.parametrize("shape", [(8, 16), (2, 4, 16)])
@pytest.mark.parametrize(
    "dtype,bias_dtype",
    [
        (dtype, bias)
        for dtype in (torch.bfloat16, torch.float16, torch.float32)
        for bias in dict.fromkeys((None, dtype, torch.float32))
    ],
)
def test_single_shard_bypasses_scatter(linear, shape, dtype, bias_dtype):
    method, matmul = linear
    torch.manual_seed(7)
    layer = _layer([12])
    x = torch.randn(shape, dtype=dtype)
    bias = None if bias_dtype is None else torch.randn(12, dtype=bias_dtype)
    expected = _reference_apply(layer, x, bias, _matmul)
    with patch.object(bnb_mod, "apply_bnb_4bit") as scatter:
        out = method.apply(layer, x, bias=bias)
    scatter.assert_not_called()
    matmul.assert_called_once()
    assert matmul.call_args.args[1].data_ptr() == layer.weight.data_ptr()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_multi_shard_preserves_output_order(linear, dtype):
    method, matmul = linear
    torch.manual_seed(11)
    layer = _layer([8, 12])
    x = torch.randn(2, 5, 16, dtype=dtype)
    bias = torch.randn(20, dtype=dtype)
    out = method.apply(layer, x, bias=bias)
    assert matmul.call_count == 2
    torch.testing.assert_close(
        out, _reference_apply(layer, x, bias, _matmul), rtol=0, atol=0
    )


def test_single_shard_respects_padded_offsets(linear):
    method, matmul = linear
    layer = _layer([12])
    padded = torch.cat(
        [
            torch.full((4, 1), 99, dtype=torch.uint8),
            layer.weight.data,
            torch.full((4, 1), 77, dtype=torch.uint8),
        ],
        dim=0,
    )
    weight = torch.nn.Parameter(padded, requires_grad=False)
    weight.bnb_shard_offsets = torch.tensor([4, 4 + layer.weight.shape[0]])
    weight.bnb_quant_state = layer.weight.bnb_quant_state
    layer = SimpleNamespace(weight=weight)

    x = torch.randn(4, 16, dtype=torch.bfloat16)
    out = method.apply(layer, x)
    matmul.assert_called_once()
    shard = matmul.call_args.args[1]
    assert shard.shape == (1, 96)
    assert shard.data_ptr() == weight[4:].data_ptr()
    torch.testing.assert_close(
        out, _reference_apply(layer, x, None, _matmul), rtol=0, atol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_real_nf4_single_shard_bitexact():
    bnb = pytest.importorskip("bitsandbytes")
    from bitsandbytes.functional import quantize_4bit

    torch.manual_seed(0)
    M, K, N = 64, 128, 256
    w_bf16 = torch.randn((N, K), device="cuda", dtype=torch.bfloat16)
    qw, qs = quantize_4bit(w_bf16, blocksize=64, quant_type="nf4")
    param = torch.nn.Parameter(qw, requires_grad=False)
    param.bnb_quant_state = {0: qs}
    param.bnb_shard_offsets = torch.tensor([0, param.numel()])
    layer = SimpleNamespace(weight=param)

    method = bnb_mod.BitsAndBytesLinearMethod(
        bnb_mod.BitsAndBytesConfig(bnb_4bit_quant_type="nf4")
    )
    for dtype in (torch.bfloat16, torch.float32):
        x = torch.randn((2, M // 2, K), device="cuda", dtype=dtype)
        for bias in (None, torch.randn((N,), device="cuda", dtype=dtype)):
            ref = _reference_apply(layer, x, bias, bnb.matmul_4bit)
            out = method.apply(layer, x, bias=bias)
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
