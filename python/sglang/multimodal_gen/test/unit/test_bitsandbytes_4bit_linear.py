# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.quantization import bitsandbytes as bnb_mod


def _make_fake_layer(shard_out_dims: list[int], in_dim: int, device: str = "cpu"):
    rows_per_shard = [(n * in_dim) // 2 for n in shard_out_dims]
    total_rows = sum(rows_per_shard)
    weight = torch.nn.Parameter(
        torch.arange(total_rows, dtype=torch.uint8, device=device).view(-1, 1),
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


def _reference_apply(layer, x: torch.Tensor, bias: torch.Tensor | None, matmul_fn):
    original_type = x.dtype
    original_shape = x.shape
    if x.ndim > 2:
        x = x.reshape(-1, x.size(-1))
    out_dim = sum(qs.shape[0] for qs in layer.weight.bnb_quant_state.values())
    out = torch.empty(x.shape[0], out_dim, dtype=torch.bfloat16, device=x.device)
    offsets = layer.weight.bnb_shard_offsets
    quant_states = layer.weight.bnb_quant_state
    cur = 0
    for i in range(len(quant_states)):
        n = quant_states[i].shape[0]
        out[:, cur : cur + n] = matmul_fn(
            x.to(torch.bfloat16),
            layer.weight[offsets[i] : offsets[i + 1]].t(),
            quant_states[i],
        )
        cur += n
    out = out.to(original_type)
    if len(original_shape) > 2:
        out = out.view(*original_shape[:-1], out.size(-1))
    if bias is not None:
        out = out + bias
    return out


def _make_stub_matmul(in_dim: int):
    calls: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []

    def fake_matmul_4bit(a: torch.Tensor, b_t: torch.Tensor, quant_state):
        calls.append((tuple(a.shape), tuple(b_t.shape), quant_state.shape[0]))
        out_dim = quant_state.shape[0]
        # Deterministic pure-tensor computation depending on a and b_t values.
        seed_val = b_t.float().mean() / 255.0 + 0.1
        proj = a.float()[:, :1].expand(a.shape[0], out_dim) * seed_val
        col_scale = torch.linspace(
            0.5, 1.5, out_dim, device=a.device, dtype=torch.float32
        )
        return (proj * col_scale).to(torch.bfloat16)

    return fake_matmul_4bit, calls


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(8, 16), (2, 4, 16)])
@pytest.mark.parametrize("bias_kind", ["none", "same", "promote_fp32"])
def test_single_shard_zerocopy_matches_reference_bitexact(dtype, shape, bias_kind):
    layer = _make_fake_layer([12], in_dim=16)
    method = object.__new__(bnb_mod.BitsAndBytesLinearMethod)

    torch.manual_seed(7)
    x = torch.randn(shape, dtype=dtype)
    if bias_kind == "none":
        bias = None
    elif bias_kind == "same":
        bias = torch.randn(12, dtype=dtype)
    else:
        bias = torch.randn(12, dtype=torch.float32)

    stub_ref, _ = _make_stub_matmul(16)
    stub_cand, calls = _make_stub_matmul(16)
    ref = _reference_apply(layer, x, bias, stub_ref)

    with patch.dict(
        "sys.modules", {"bitsandbytes": SimpleNamespace(matmul_4bit=stub_cand)}
    ):
        with patch.object(
            bnb_mod,
            "apply_bnb_4bit",
            side_effect=AssertionError("single-shard path must bypass apply_bnb_4bit"),
        ):
            out = method.apply(layer, x, bias=bias)

    assert len(calls) == 1
    assert out.dtype == ref.dtype
    assert out.shape == ref.shape
    assert torch.equal(out, ref)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_multi_shard_matches_reference_bitexact(dtype):
    layer = _make_fake_layer([8, 12], in_dim=16)
    method = object.__new__(bnb_mod.BitsAndBytesLinearMethod)

    torch.manual_seed(11)
    x = torch.randn((2, 5, 16), dtype=dtype)
    bias = torch.randn(20, dtype=dtype)

    stub_ref, _ = _make_stub_matmul(16)
    stub_cand, calls = _make_stub_matmul(16)
    ref = _reference_apply(layer, x, bias, stub_ref)

    with patch.dict(
        "sys.modules", {"bitsandbytes": SimpleNamespace(matmul_4bit=stub_cand)}
    ):
        out = method.apply(layer, x, bias=bias)

    assert len(calls) == 2
    assert out.dtype == ref.dtype
    assert out.shape == ref.shape
    assert torch.equal(out, ref)


def test_single_shard_non_full_offset_slice_matches_reference():
    layer = _make_fake_layer([12], in_dim=16)
    # Pad extra rows to verify non-full slice offsets still slice accurately.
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

    method = object.__new__(bnb_mod.BitsAndBytesLinearMethod)
    x = torch.randn((4, 16), dtype=torch.bfloat16)

    stub_ref, _ = _make_stub_matmul(16)
    stub_cand, calls = _make_stub_matmul(16)
    ref = _reference_apply(layer, x, None, stub_ref)

    with patch.dict(
        "sys.modules", {"bitsandbytes": SimpleNamespace(matmul_4bit=stub_cand)}
    ):
        out = method.apply(layer, x, bias=None)

    assert len(calls) == 1
    assert calls[0][1] == (1, (12 * 16) // 2)
    assert torch.equal(out, ref)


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

    method = object.__new__(bnb_mod.BitsAndBytesLinearMethod)
    for dtype in (torch.bfloat16, torch.float32):
        x = torch.randn((2, M // 2, K), device="cuda", dtype=dtype)
        for bias in (None, torch.randn((N,), device="cuda", dtype=dtype)):
            ref = _reference_apply(layer, x, bias, bnb.matmul_4bit)
            out = method.apply(layer, x, bias=bias)
            assert out.dtype == ref.dtype
            assert out.shape == ref.shape
            assert torch.equal(out, ref)
