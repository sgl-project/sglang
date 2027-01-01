# SPDX-License-Identifier: Apache-2.0
"""Parity, validation, CUDA graph, and MoE weight-packing invariants for SM12x dual-output BF16 GEMV."""

import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.gemm.sm12x_bf16_gemv import (
    sm12x_bf16_gemv_dual,
    use_sm12x_bf16_gemv_dual,
)
from sglang.srt import runtime_context as rc
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models.qwen2_moe import Qwen2MoeMLP, Qwen2MoeSparseMoeBlock
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_arch().is_sm(12)),
    reason="SM12x required",
)


@pytest.mark.parametrize("n0,n1,k", [(256, 4096, 2048), (128, 1024, 2560)])
@pytest.mark.parametrize("rows", [1, 4, 16, 17, 32, 33, 96, 128])
@torch.inference_mode()
def test_dual_gemv_parity_and_row_independence(n0: int, n1: int, k: int, rows: int):
    gen = torch.Generator(device="cuda").manual_seed(n0 + n1 + k + rows)
    x = torch.randn((rows, k), dtype=torch.bfloat16, device="cuda", generator=gen)
    w = (
        torch.randn((n0 + n1, k), dtype=torch.bfloat16, device="cuda", generator=gen)
        / k**0.5
    )
    assert use_sm12x_bf16_gemv_dual(x, w, n0)

    y0, y1 = sm12x_bf16_gemv_dual(x, w, n0)
    ref0 = (x.float() @ w[:n0].float().T).to(torch.bfloat16)
    ref1 = (x.float() @ w[n0:].float().T).to(torch.bfloat16)
    assert y0.shape == (rows, n0) and y0.is_contiguous()
    assert y1.shape == (rows, n1) and y1.is_contiguous()
    torch.testing.assert_close(y0, ref0, atol=2e-2, rtol=1.6e-2)
    torch.testing.assert_close(y1, ref1, atol=2e-2, rtol=1.6e-2)

    # Row 0 must match standalone single-row execution within BF16 rounding.
    alone0, alone1 = sm12x_bf16_gemv_dual(x[:1].contiguous(), w, n0)
    torch.testing.assert_close(y0[0], alone0[0], atol=2e-2, rtol=1.6e-2)
    torch.testing.assert_close(y1[0], alone1[0], atol=2e-2, rtol=1.6e-2)


@pytest.mark.parametrize("rows", [4, 24, 96])
@torch.inference_mode()
def test_dual_gemv_cuda_graph(rows: int):
    torch.manual_seed(rows)
    x = torch.randn((rows, 2048), dtype=torch.bfloat16, device="cuda")
    w = torch.randn((256 + 4096, 2048), dtype=torch.bfloat16, device="cuda") / 45.0
    exp0, exp1 = sm12x_bf16_gemv_dual(x, w, 256)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cap0, cap1 = sm12x_bf16_gemv_dual(x, w, 256)
    graph.replay()
    assert torch.equal(cap0, exp0)
    assert torch.equal(cap1, exp1)


def test_dual_gemv_rejects_invalid_operands():
    x = torch.randn((16, 64), dtype=torch.bfloat16, device="cuda")
    w = torch.randn((96, 64), dtype=torch.bfloat16, device="cuda")

    bad_cases = (
        ("non_unit_x_stride", x[:, ::2], w[:, :32].contiguous(), 32),
        ("non_unit_w_stride", x[:, :32].contiguous(), w[:, ::2], 32),
        ("wrong_dtype_fp16", x.to(torch.float16), w.to(torch.float16), 32),
        ("wrong_dtype_fp32", x.float(), w.float(), 32),
        ("cpu_tensor", x.cpu(), w.cpu(), 32),
        ("mixed_device", x, w.cpu(), 32),
        ("m_zero", x[:0], w, 32),
        (
            "m_over_128",
            torch.randn((129, 64), dtype=torch.bfloat16, device="cuda"),
            w,
            32,
        ),
        ("k_mismatch", x[:, :32].contiguous(), w, 32),
        ("n0_unaligned", x, w, 16),
        ("n0_zero", x, w, 0),
        ("n0_equals_n_total", x, w, 96),
        ("3d_input", x.view(2, 8, 64), w, 32),
    )
    for name, bx, bw, n0 in bad_cases:
        assert not use_sm12x_bf16_gemv_dual(bx, bw, n0), name
        with pytest.raises(ValueError):
            sm12x_bf16_gemv_dual(bx, bw, n0)

    x_grad = x.clone().requires_grad_(True)
    assert not use_sm12x_bf16_gemv_dual(x_grad, w, 32)
    with pytest.raises(ValueError, match="autograd"):
        sm12x_bf16_gemv_dual(x_grad, w, 32)


@contextmanager
def _server_args_context(**fields):
    rc.reset_context()
    server_args = ServerArgs(model_path="dummy")
    server_args.resolve_once()
    if fields:
        declare_resolution(server_args, "test_sm12x_bf16_gemv_dual", **fields)
    rc.get_context().set_server_args(server_args)
    try:
        yield server_args
    finally:
        rc.reset_context()


def _make_cuda_moe_block_stub(n_router: int = 32, n_shared: int = 64, k: int = 64):
    torch.manual_seed(0)
    gate_w = torch.randn((n_router, k), dtype=torch.bfloat16, device="cuda")
    shared_w = torch.randn((n_shared, k), dtype=torch.bfloat16, device="cuda")
    gate = SimpleNamespace(
        quant_method=UnquantizedLinearMethod(),
        bias=None,
        weight=nn.Parameter(gate_w, requires_grad=False),
    )
    gate_up = SimpleNamespace(
        quant_method=UnquantizedLinearMethod(),
        bias=None,
        weight=nn.Parameter(shared_w, requires_grad=False),
    )
    block = SimpleNamespace(
        _fused_router_shared_weight=None,
        _fused_router_width=0,
        enable_shared_expert_fusion=False,
        gate=gate,
        shared_expert=SimpleNamespace(gate_up_proj=gate_up),
    )
    return block, gate_w.clone(), shared_w.clone()


@torch.inference_mode()
def test_moe_weight_packing_aliasing_and_pointer_guards():
    block, orig_gate, orig_shared = _make_cuda_moe_block_stub()
    with _server_args_context(
        enable_memory_saver=False,
        load_format="auto",
        speculative_draft_load_format=None,
        weight_cache_mode="off",
        enable_lora=False,
        lora_paths=None,
    ):
        assert Qwen2MoeSparseMoeBlock.finalize_fused_router_shared_gate_up(block)
        fused = block._fused_router_shared_weight
        assert fused is not None and block._fused_router_width == 32
        assert torch.equal(fused[:32], orig_gate)
        assert torch.equal(fused[32:], orig_shared)

        # In-place updates remain coherent through shared storage.
        block.gate.weight.data.fill_(1.5)
        block.shared_expert.gate_up_proj.weight.data.fill_(-2.0)
        assert torch.all(fused[:32] == 1.5)
        assert torch.all(fused[32:] == -2.0)

        x = torch.randn((8, 64), dtype=torch.bfloat16, device="cuda")
        assert Qwen2MoeSparseMoeBlock._can_use_fused_router_shared_gate_up(block, x)

        # Out-of-place parameter replacement disables the fused path.
        block.gate.weight = nn.Parameter(
            torch.zeros((32, 64), dtype=torch.bfloat16, device="cuda"),
            requires_grad=False,
        )
        assert not Qwen2MoeSparseMoeBlock._can_use_fused_router_shared_gate_up(block, x)


def test_moe_finalize_rejects_unsafe_rebind_modes():
    cases = (
        dict(enable_memory_saver=True),
        dict(load_format="remote_instance"),
        dict(speculative_draft_load_format="remote_instance"),
        dict(weight_cache_mode="read"),
        dict(enable_lora=True),
        dict(lora_paths=["adapter"]),
    )
    for overrides in cases:
        block, _, _ = _make_cuda_moe_block_stub()
        base = dict(
            enable_memory_saver=False,
            load_format="auto",
            speculative_draft_load_format=None,
            weight_cache_mode="off",
            enable_lora=False,
            lora_paths=None,
        )
        base.update(overrides)
        with _server_args_context(**base):
            assert not Qwen2MoeSparseMoeBlock.finalize_fused_router_shared_gate_up(
                block
            )
            assert block._fused_router_shared_weight is None


def test_can_use_checks_is_compiling_before_data_ptr():
    class _NoDataPtrTensor:
        def data_ptr(self) -> int:
            raise AssertionError("data_ptr() must not be called during torch.compile")

    trap = _NoDataPtrTensor()
    block = SimpleNamespace(
        _fused_router_shared_weight=trap,
        _fused_router_width=32,
        gate=SimpleNamespace(weight=trap),
        shared_expert=SimpleNamespace(gate_up_proj=SimpleNamespace(weight=trap)),
    )
    x = torch.zeros((4, 64), dtype=torch.bfloat16, device="cuda")
    with mock.patch("torch.compiler.is_compiling", return_value=True):
        assert not Qwen2MoeSparseMoeBlock._can_use_fused_router_shared_gate_up(block, x)


@torch.inference_mode()
def test_mlp_forward_from_gate_up_matches_forward():
    torch.manual_seed(7)
    gate_up_linear = nn.Linear(64, 64, bias=False, device="cuda", dtype=torch.bfloat16)
    down_linear = nn.Linear(32, 64, bias=False, device="cuda", dtype=torch.bfloat16)

    def _act(t: torch.Tensor) -> torch.Tensor:
        g, u = t.chunk(2, dim=-1)
        return torch.nn.functional.silu(g) * u

    mlp = SimpleNamespace(
        gate_up_proj=lambda t: (gate_up_linear(t), None),
        down_proj=lambda t: (down_linear(t), None),
        act_fn=_act,
        _enable_silu_fp4_quant_fusion=False,
    )
    mlp.forward_from_gate_up = lambda gu: Qwen2MoeMLP.forward_from_gate_up(mlp, gu)

    x = torch.randn((8, 64), device="cuda", dtype=torch.bfloat16)
    expected = Qwen2MoeMLP.forward(mlp, x)
    gu, _ = mlp.gate_up_proj(x)
    assert torch.equal(Qwen2MoeMLP.forward_from_gate_up(mlp, gu), expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
