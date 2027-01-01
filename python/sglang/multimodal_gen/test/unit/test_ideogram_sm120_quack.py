# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.quantization.weight_only_fp8 import (
    FP8_WEIGHT_DTYPE,
    WeightOnlyFP8Linear,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits import ideogram_sm120_quack as qm
from sglang.multimodal_gen.runtime.models.dits.ideogram import (
    Ideogram4MLP,
    Ideogram4QuantizedLinear,
    _ideogram_swiglu,
)


def _require_sm120_quack() -> None:
    if not torch.cuda.is_available() or not qm.is_sm120_quack_supported(
        torch.device("cuda")
    ):
        pytest.skip("SM120 188-SM CUDA GPU with QuACK is required")


def _rms(t: torch.Tensor) -> float:
    return float(t.double().pow(2).mean().sqrt().item())


def _make_fp8_linear(
    in_f: int, out_f: int, w_bf16: torch.Tensor
) -> WeightOnlyFP8Linear:
    mod = WeightOnlyFP8Linear(in_f, out_f, bias=False, enable_fused_w8a8=False).cuda()
    scale = w_bf16.abs().amax(dim=1).clamp(min=1e-6).float() / 448.0
    q = (w_bf16.float() / scale.unsqueeze(1)).clamp(-448.0, 448.0).to(FP8_WEIGHT_DTYPE)
    mod.weight.data.copy_(q)
    mod.weight_scale.data.copy_(scale)
    mod._fp8_dequant_decided = False
    return mod


def test_should_use_quack_linear_predicates():
    # Eligible Ideogram-4.6 shapes
    assert qm._should_use_quack_linear("qkv", 4160, 13824, 4608)
    assert qm._should_use_quack_linear("qkv", 4608, 13824, 4608)
    assert qm._should_use_quack_linear("qkv", 9280, 13824, 4608)
    assert qm._should_use_quack_linear("o", 4160, 4608, 4608)
    assert qm._should_use_quack_linear("o", 9472, 4608, 4608)
    assert qm._should_use_quack_linear("w2", 4160, 4608, 12288)
    assert qm._should_use_quack_linear("w2", 16512, 4608, 12288)

    # Ineligible shapes where cuBLAS is faster must fall back cleanly
    assert not qm._should_use_quack_linear("qkv", 5120, 13824, 4608)
    assert not qm._should_use_quack_linear("qkv", 4352, 13824, 4608)
    assert not qm._should_use_quack_linear("o", 5120, 4608, 4608)
    assert not qm._should_use_quack_linear("o", 9280, 4608, 4608)
    assert not qm._should_use_quack_linear("w2", 4224, 4608, 12288)
    assert not qm._should_use_quack_linear("w2", 5120, 4608, 12288)
    assert not qm._should_use_quack_linear("w2", 9280, 4608, 12288)
    assert not qm._should_use_quack_linear("unknown", 4160, 4608, 4608)


@torch.no_grad()
def test_sm120_quack_swiglu_and_linears_fp64_parity_and_exact_fallback():
    _require_sm120_quack()
    torch.manual_seed(0)
    exact_batch = SimpleNamespace(sampling_params=SimpleNamespace(quality="exact"))
    lossless_batch = SimpleNamespace(
        sampling_params=SimpleNamespace(quality="lossless")
    )

    # 1. Plain BF16 Ideogram4MLP SwiGLU + w2 FP64 oracle parity & exact fallback
    mlp = (
        Ideogram4MLP(4608, 12288, use_weight_only_fp8_linears=False)
        .cuda()
        .to(torch.bfloat16)
    )
    mlp.w1.weight.data.normal_(0.0, 0.02)
    mlp.w3.weight.data.normal_(0.0, 0.02)
    mlp.w2.weight.data.normal_(0.0, 0.02)
    w1_orig = mlp.w1.weight.data.clone()
    w3_orig = mlp.w3.weight.data.clone()

    x = torch.randn(1, 512, 4608, device="cuda", dtype=torch.bfloat16) * 0.5
    ref_sw_bf16 = _ideogram_swiglu(F.linear(x, w1_orig), F.linear(x, w3_orig))
    ref_sw_f64 = F.silu(F.linear(x.double(), w1_orig.double())) * F.linear(
        x.double(), w3_orig.double()
    )

    with set_forward_context(None, None, forward_batch=exact_batch, quality="exact"):
        assert qm.try_sm120_quack_swiglu(mlp, x) is None

    with set_forward_context(
        None, None, forward_batch=lossless_batch, quality="lossless"
    ):
        cand_sw = qm.try_sm120_quack_swiglu(mlp, x)
    assert cand_sw is not None and cand_sw.shape == (1, 512, 12288)
    assert (
        _rms(cand_sw.double() - ref_sw_f64)
        <= _rms(ref_sw_bf16.double() - ref_sw_f64) * 1.05
    )

    # After w13 packing, quality="exact" must still match unpacked weights bit-for-bit
    with set_forward_context(None, None, forward_batch=exact_batch, quality="exact"):
        exact_after_pack = _ideogram_swiglu(mlp.w1(x), mlp.w3(x))
    assert torch.equal(exact_after_pack, ref_sw_bf16)

    # Live in-place weight update and tensor replacement stay coherent with packed w13
    delta = torch.randn_like(mlp.w1.weight.data) * 0.01
    mlp.w1.weight.data.copy_(w1_orig + delta)
    ref_upd = F.silu(F.linear(x.double(), (w1_orig + delta).double())) * F.linear(
        x.double(), w3_orig.double()
    )
    with set_forward_context(
        None, None, forward_batch=lossless_batch, quality="lossless"
    ):
        cand_upd = qm.try_sm120_quack_swiglu(mlp, x)
    assert cand_upd is not None
    assert _rms(cand_upd.double() - ref_upd) < 1e-2

    new_w3 = torch.randn_like(w3_orig) * 0.02
    mlp.w3.weight.data = new_w3
    ref_rep = F.silu(F.linear(x.double(), (w1_orig + delta).double())) * F.linear(
        x.double(), new_w3.double()
    )
    with set_forward_context(
        None, None, forward_batch=lossless_batch, quality="lossless"
    ):
        cand_rep = qm.try_sm120_quack_swiglu(mlp, x)
    assert cand_rep is not None
    assert _rms(cand_rep.double() - ref_rep) < 1e-2

    # 2. Linear projections (qkv, o, w2) on BF16 and storage-only FP8 linears
    for role, m, in_f, out_f in [
        ("qkv", 512, 4608, 13824),
        ("o", 512, 4608, 4608),
        ("w2", 4160, 12288, 4608),
    ]:
        lin = (
            Ideogram4QuantizedLinear(in_f, out_f, bias=False).cuda().to(torch.bfloat16)
        )
        lin.weight.data.normal_(0.0, 0.02)
        inp = torch.randn(1, m, in_f, device="cuda", dtype=torch.bfloat16) * 0.5
        ref_f64 = F.linear(inp.double(), lin.weight.data.double())
        ref_bf16 = F.linear(inp, lin.weight.data)

        with set_forward_context(
            None, None, forward_batch=exact_batch, quality="exact"
        ):
            assert qm.try_sm120_quack_linear(lin, inp, role) is None

        with set_forward_context(
            None, None, forward_batch=lossless_batch, quality="lossless"
        ):
            out = qm.try_sm120_quack_linear(lin, inp, role)
        assert out is not None and out.shape == (1, m, out_f)
        assert _rms(out.double() - ref_f64) <= _rms(ref_bf16.double() - ref_f64) * 1.10

        # Storage-only FP8 linear auto-promotes once and routes through QuACK
        fp8_lin = _make_fp8_linear(in_f, out_f, lin.weight.data)
        with set_forward_context(
            None, None, forward_batch=lossless_batch, quality="lossless"
        ):
            out_fp8 = qm.try_sm120_quack_linear(fp8_lin, inp, role)
        assert out_fp8 is not None and fp8_lin.weight.dtype is torch.bfloat16
        fp8_ref = F.linear(inp.double(), fp8_lin.weight.data.double())
        assert (
            _rms(out_fp8.double() - fp8_ref)
            <= _rms(F.linear(inp, fp8_lin.weight.data).double() - fp8_ref) * 1.10
        )


@torch.no_grad()
def test_sm120_quack_cold_capture_guard_and_cuda_graph_replay():
    _require_sm120_quack()
    torch.manual_seed(7)
    lossless_batch = SimpleNamespace(
        sampling_params=SimpleNamespace(quality="lossless")
    )

    mlp = (
        Ideogram4MLP(4608, 12288, use_weight_only_fp8_linears=False)
        .cuda()
        .to(torch.bfloat16)
    )
    mlp.w1.weight.data.normal_(0.0, 0.02)
    mlp.w3.weight.data.normal_(0.0, 0.02)
    mlp.w2.weight.data.normal_(0.0, 0.02)

    m_test = 384
    x = torch.randn(1, m_test, 4608, device="cuda", dtype=torch.bfloat16) * 0.5
    cold_key = ("swiglu", m_test, 24576, 4608)
    qm._SM120_QUACK_WARMED.discard(cold_key)

    # Cold shape must return None during stream capture (no JIT inside capture)
    s = torch.cuda.Stream()
    g_cold = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        _ = mlp.w1(x)
        with (
            torch.cuda.graph(g_cold, stream=s),
            set_forward_context(
                None, None, forward_batch=lossless_batch, quality="lossless"
            ),
        ):
            cold_res = qm.try_sm120_quack_swiglu(mlp, x)
    assert cold_res is None
    assert cold_key not in qm._SM120_QUACK_WARMED

    # Eager warmup registers shape; subsequent CUDA graph capture & replay match eager
    with set_forward_context(
        None, None, forward_batch=lossless_batch, quality="lossless"
    ):
        eager_out = qm.try_sm120_quack_swiglu(mlp, x)
    assert eager_out is not None
    assert cold_key in qm._SM120_QUACK_WARMED

    static_x = x.clone()
    g_warm = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with (
            torch.cuda.graph(g_warm, stream=s),
            set_forward_context(
                None, None, forward_batch=lossless_batch, quality="lossless"
            ),
        ):
            graphed_out = qm.try_sm120_quack_swiglu(mlp, static_x)
    assert graphed_out is not None
    g_warm.replay()
    torch.cuda.synchronize()
    assert torch.equal(graphed_out, eager_out)
