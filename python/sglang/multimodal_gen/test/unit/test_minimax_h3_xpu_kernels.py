# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 on XPU dispatches its DiT elementwise ops to the bit-exact sgl-kernel ops.

quality="exact" relies on these ops reproducing the eager bf16 chain, so a generic
fused path must not replace them there, and inputs an op rejects must keep the
existing path instead of raising. Runs on CPU: the platform and kernels are mocked.
"""

from unittest.mock import Mock

import pytest
import torch

from sglang.kernels.ops.diffusion.norm import (
    rmsnorm_indexed_scale_shift_sycl as adaln_sycl,
)
from sglang.kernels.ops.diffusion.sites.bitexact_gate import BitExactFusionGate
from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MiniMaxH3DiTArchConfig,
)
from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as h3

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")


@pytest.fixture(autouse=True)
def _fresh_gates(monkeypatch):
    # the gate is module-level and remembers the first verdict for the process
    monkeypatch.setattr(
        h3, "_XPU_RMSNORM_ADALN", BitExactFusionGate("_XPU_RMSNORM_ADALN")
    )


class _XpuPlatform:
    """The real platform object, reporting XPU instead of CUDA."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def is_cuda(self):
        return False

    def is_xpu(self):
        return True


class _XpuTensor(torch.Tensor):
    @property
    def device(self):
        return torch.device("xpu", 0)

    @property
    def is_xpu(self):
        return True


def _xpu(t):
    return t.as_subclass(_XpuTensor)


# Q/K RMSNorm + RoPE: sgl_kernel.fused_inplace_qknorm_rope(..., round_norm_before_rope=True)


class _StopAfterQKNormRope(Exception):
    pass


def _xpu_attention(monkeypatch, kernel, can_use=None):
    monkeypatch.setattr(h3, "current_platform", _XpuPlatform(h3.current_platform))
    monkeypatch.setattr(h3, "_xpu_fused_qknorm_rope", kernel)
    # None: sgl_kernel builds without round_norm_before_rope (or not on XPU)
    if can_use is None and kernel is not None:
        can_use = Mock(return_value=True)
    monkeypatch.setattr(h3, "_xpu_can_use_qknorm_rope", can_use)
    # even when the shared fused-qknorm helper accepts the shape, XPU must not use it
    monkeypatch.setattr(h3, "can_use_fused_inplace_qknorm_rope", lambda *a, **k: True)
    with torch.device("meta"):
        return h3.MiniMaxH3Attention(
            MiniMaxH3DiTArchConfig(), None, prefix="blocks.0.attn"
        )


def test_qknorm_rope_without_exact_kernel_keeps_eager_chain(monkeypatch):
    attention = _xpu_attention(monkeypatch, None)
    assert not attention._use_xpu_qknorm_rope
    assert not attention._use_fused_qknorm_rope


@pytest.mark.parametrize("op_accepts", [True, False])
def test_qknorm_rope_asks_the_op_whether_it_supports_h3(monkeypatch, op_accepts):
    # the shape rules come from sgl_kernel's own can_use check, not a copy in the model
    can_use = Mock(return_value=op_accepts)
    attention = _xpu_attention(monkeypatch, Mock(), can_use=can_use)
    arch = MiniMaxH3DiTArchConfig()
    can_use.assert_called_once_with(
        arch.attention_head_dim,
        6 * arch.rope_inv_freq_len,
        True,
        torch.bfloat16,
        cache_dtype=torch.float32,
        round_norm_before_rope=True,
    )
    assert attention._use_xpu_qknorm_rope is op_accepts


def test_qknorm_rope_attend_calls_kernel_with_round_norm_before_rope(monkeypatch):
    kernel = Mock(side_effect=_StopAfterQKNormRope)
    attention = _xpu_attention(monkeypatch, kernel)
    shared_fused = Mock(side_effect=AssertionError("shared fused path used on XPU"))
    monkeypatch.setattr(h3, "fused_inplace_qknorm_rope", shared_fused)

    tokens, heads, head_dim = 4, attention.num_heads, attention.head_dim
    q, k, v = torch.zeros(3, tokens, heads, head_dim, dtype=torch.bfloat16).unbind(0)
    rope_dim = 6 * MiniMaxH3DiTArchConfig().rope_inv_freq_len
    cos_sin_cache = torch.zeros(tokens, rope_dim, dtype=torch.bfloat16)
    positions = torch.arange(tokens, dtype=torch.int32)

    with pytest.raises(_StopAfterQKNormRope):
        attention._attend(
            torch.zeros(tokens, 1),
            q,
            k,
            v,
            rope_cache=(cos_sin_cache, positions),
            cu_seqlens=torch.tensor([0, tokens], dtype=torch.int32),
            cu_seqlens_host=(0, tokens),
            max_seqlen=tokens,
            subblock_sparse_query_block_mask=None,
            ulysses_active=False,
            ring_active=False,
        )

    shared_fused.assert_not_called()
    kernel.assert_called_once()
    args, kwargs = kernel.call_args
    assert args[0] is q and args[1] is k
    # eager RoPE computes in fp32; an fp32 cache makes the kernel round once, as it does
    assert args[4].dtype == torch.float32 and torch.equal(
        args[4], cos_sin_cache.float()
    )
    assert kwargs["is_neox"] is True
    assert kwargs["round_norm_before_rope"] is True
    assert kwargs["head_dim"] == head_dim and kwargs["rope_dim"] == rope_dim
    assert kwargs["eps"] == attention.q_norm.eps


def _qknorm_rope_inputs(attention, tokens=4):
    q, k = torch.randn(2, tokens, attention.num_heads, attention.head_dim).bfloat16()
    rope_dim = 6 * MiniMaxH3DiTArchConfig().rope_inv_freq_len
    cache = torch.randn(tokens, rope_dim).bfloat16()
    return q, k, cache, torch.arange(tokens, dtype=torch.int32)


def test_qknorm_rope_runs_kernel_in_place_without_an_eager_check(monkeypatch):
    # every quality, as on CUDA: the kernel alone, in place, on every call
    kernel = Mock()
    attention = _xpu_attention(monkeypatch, kernel)
    q, k, cache, positions = _qknorm_rope_inputs(attention)
    eager = Mock(
        side_effect=AssertionError("the XPU kernel must not run the eager chain")
    )
    monkeypatch.setattr(h3, "_apply_qk_norm_rope", eager)

    for _ in range(3):
        out_q, out_k = attention._xpu_qknorm_rope(q, k, cache, positions)
        assert out_q is q and out_k is k

    assert kernel.call_count == 3
    assert all(c.args[0] is q and c.args[1] is k for c in kernel.call_args_list)
    eager.assert_not_called()


# RMSNorm + indexed AdaLN: sgl_kernel.rmsnorm_indexed_scale_shift


def _use_xpu_adaln_kernel(monkeypatch, kernel):
    # the op's real input checks, with the kernel stubbed (None: builds without the op)
    monkeypatch.setattr(adaln_sycl, "_rmsnorm_indexed_scale_shift", kernel)
    monkeypatch.setattr(
        h3,
        "_xpu_can_use_rmsnorm_indexed_scale_shift",
        adaln_sycl.can_use_rmsnorm_indexed_scale_shift_sycl,
    )
    monkeypatch.setattr(h3, "_xpu_rmsnorm_indexed_scale_shift", kernel)


def _adaln_inputs(rows=6, hidden=16, tables=3):
    x = _xpu(torch.randn(rows, hidden, dtype=torch.bfloat16))
    norm = torch.nn.RMSNorm(hidden, eps=1e-6, dtype=torch.bfloat16)
    norm.weight = torch.nn.Parameter(_xpu(norm.weight.detach()))
    # H3 slices shift/scale out of one [tables, 6 * hidden] AdaLN projection
    table = _xpu(torch.randn(tables, 6 * hidden, dtype=torch.bfloat16))
    shift, scale = table[:, :hidden], table[:, hidden : 2 * hidden]
    indices = _xpu(torch.arange(rows, dtype=torch.int64) % tables)
    return x, norm, shift, scale, indices


def test_rmsnorm_adaln_exact_quality_uses_kernel(monkeypatch):
    h3._XPU_RMSNORM_ADALN.mark_verified()
    x, norm, shift, scale, indices = _adaln_inputs()
    result = x.clone()
    kernel = Mock(return_value=result)
    _use_xpu_adaln_kernel(monkeypatch, kernel)
    triton = Mock(side_effect=AssertionError("single-rounding path used for exact"))
    monkeypatch.setattr(h3, "rmsnorm_indexed_scale_shift", triton)

    out = h3._modulate_rmsnorm_scale_shift(
        x, norm, shift, scale, indices, dtype=torch.bfloat16, fused=False
    )

    assert out is result
    kernel.assert_called_once_with(x, norm.weight, shift, scale, indices, 1e-6)
    triton.assert_not_called()


def test_rmsnorm_adaln_fused_quality_keeps_faster_triton_kernel(monkeypatch):
    # lossless / high allow one rounding; that Triton kernel is ~2x faster on CRI
    x, norm, shift, scale, indices = _adaln_inputs()
    kernel = Mock(side_effect=AssertionError("slower exact kernel used for fused"))
    _use_xpu_adaln_kernel(monkeypatch, kernel)
    triton = Mock(return_value=x.clone())
    monkeypatch.setattr(h3, "rmsnorm_indexed_scale_shift", triton)
    monkeypatch.setattr(h3, "can_use_rmsnorm_indexed_scale_shift", lambda *a: True)

    h3._modulate_rmsnorm_scale_shift(
        x, norm, shift, scale, indices, dtype=torch.bfloat16, fused=True
    )

    triton.assert_called_once()
    kernel.assert_not_called()


def test_rmsnorm_adaln_kernel_gets_dtype_epsilon_when_norm_has_none(monkeypatch):
    # the kernel rejects eps <= 0, and nn.RMSNorm(eps=None) means the dtype's epsilon
    h3._XPU_RMSNORM_ADALN.mark_verified()
    x, norm, shift, scale, indices = _adaln_inputs()
    norm.eps = None
    kernel = Mock(return_value=x.clone())
    _use_xpu_adaln_kernel(monkeypatch, kernel)
    h3._modulate_rmsnorm_scale_shift(
        x, norm, shift, scale, indices, dtype=torch.bfloat16
    )
    assert kernel.call_args.args[5] == torch.finfo(torch.bfloat16).eps


@pytest.mark.parametrize("case", ["old_wheel", "strided_rows", "strided_indices"])
def test_rmsnorm_adaln_unsupported_input_keeps_chain(monkeypatch, case):
    x, norm, shift, scale, indices = _adaln_inputs()
    kernel = Mock(side_effect=AssertionError("kernel would raise on this input"))
    _use_xpu_adaln_kernel(monkeypatch, kernel)
    if case == "old_wheel":  # sgl_kernel builds without the op
        _use_xpu_adaln_kernel(monkeypatch, None)
    elif case == "strided_rows":
        x = _xpu(torch.randn(6, 32, dtype=torch.bfloat16))[:, :16]
    elif case == "strided_indices":  # the op requires indices.stride(0) == 1
        indices = _xpu(torch.arange(12, dtype=torch.int64) % 3)[::2]
    chain = Mock(return_value=x)
    monkeypatch.setattr(h3, "_modulate_scale_shift", chain)

    h3._modulate_rmsnorm_scale_shift(
        x, norm, shift, scale, indices, dtype=torch.bfloat16
    )

    kernel.assert_not_called()
    chain.assert_called_once()


@pytest.mark.parametrize("kernel_matches_eager", [True, False])
def test_rmsnorm_adaln_first_call_checks_kernel_against_eager(
    monkeypatch, kernel_matches_eager
):
    x, norm, shift, scale, indices = _adaln_inputs()
    eager = _xpu(torch.randn_like(x))
    monkeypatch.setattr(h3, "_modulate_scale_shift", Mock(return_value=eager))
    kernel_out = eager.clone() if kernel_matches_eager else eager + 1
    kernel = Mock(return_value=kernel_out)
    _use_xpu_adaln_kernel(monkeypatch, kernel)

    out = h3._modulate_rmsnorm_scale_shift(
        x, norm, shift, scale, indices, dtype=torch.bfloat16
    )

    kernel.assert_called_once()
    assert out is (kernel_out if kernel_matches_eager else eager)
    assert h3._XPU_RMSNORM_ADALN.disabled is not kernel_matches_eager
