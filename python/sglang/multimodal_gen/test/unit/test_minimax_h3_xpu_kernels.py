# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 on XPU dispatches its DiT elementwise ops to the bit-exact sgl-kernel ops.

quality="exact" relies on these ops reproducing the eager bf16 chain, so a generic
fused path must not replace them there, and inputs an op rejects must keep the
existing path instead of raising. Runs on CPU: the platform and kernels are mocked.
"""

from unittest.mock import Mock

import pytest
import torch

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MiniMaxH3DiTArchConfig,
)
from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as h3

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")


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


def _xpu_attention(monkeypatch, kernel):
    monkeypatch.setattr(h3, "current_platform", _XpuPlatform(h3.current_platform))
    monkeypatch.setattr(h3, "_xpu_fused_qknorm_rope", kernel)
    # even when the shared fused-qknorm helper accepts the shape, XPU must not use it
    monkeypatch.setattr(h3, "can_use_fused_inplace_qknorm_rope", lambda *a, **k: True)
    with torch.device("meta"):
        return h3.MiniMaxH3Attention(
            MiniMaxH3DiTArchConfig(), None, prefix="blocks.0.attn"
        )


def test_qknorm_rope_without_exact_kernel_keeps_eager_chain(monkeypatch):
    # sgl_kernel builds without round_norm_before_rope leave _xpu_fused_qknorm_rope None
    attention = _xpu_attention(monkeypatch, None)
    assert not attention._use_xpu_qknorm_rope
    assert not attention._use_fused_qknorm_rope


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
    assert args[4].dtype == torch.float32  # bf16 cache values passed as fp32
    assert args[6] is True  # NeoX
    assert kwargs["round_norm_before_rope"] is True
    assert kwargs["head_dim"] == head_dim and kwargs["rope_dim"] == rope_dim
    assert kwargs["eps"] == attention.q_norm.eps


# RMSNorm + indexed AdaLN: sgl_kernel.rmsnorm_indexed_scale_shift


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
    x, norm, shift, scale, indices = _adaln_inputs()
    result = x.clone()
    kernel = Mock(return_value=result)
    monkeypatch.setattr(h3, "_xpu_rmsnorm_indexed_scale_shift", kernel)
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
    monkeypatch.setattr(h3, "_xpu_rmsnorm_indexed_scale_shift", kernel)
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
    x, norm, shift, scale, indices = _adaln_inputs()
    norm.eps = None
    kernel = Mock(return_value=x.clone())
    monkeypatch.setattr(h3, "_xpu_rmsnorm_indexed_scale_shift", kernel)
    h3._modulate_rmsnorm_scale_shift(
        x, norm, shift, scale, indices, dtype=torch.bfloat16
    )
    assert kernel.call_args.args[5] == torch.finfo(torch.bfloat16).eps


@pytest.mark.parametrize("case", ["old_wheel", "strided_rows", "strided_indices"])
def test_rmsnorm_adaln_unsupported_input_keeps_chain(monkeypatch, case):
    x, norm, shift, scale, indices = _adaln_inputs()
    kernel = Mock(side_effect=AssertionError("kernel would raise on this input"))
    monkeypatch.setattr(h3, "_xpu_rmsnorm_indexed_scale_shift", kernel)
    if case == "old_wheel":  # sgl_kernel builds without the op
        monkeypatch.setattr(h3, "_xpu_rmsnorm_indexed_scale_shift", None)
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
