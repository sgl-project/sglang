"""Bit-exact parity tests for fused sigmoid top-k + linear NVFP4 quant (SM100+)."""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops.moe import sigmoid_topk_nvfp4_quant
from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_requires_sm100 = pytest.mark.skipif(
    torch.version.cuda is None
    or getattr(torch.version, "hip", None) is not None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 10,
    reason="sigmoid_topk_nvfp4_quant requires CUDA SM100+",
)


@_requires_sm100
@pytest.mark.parametrize("m", [1, 16, 128])
@pytest.mark.parametrize("score_dtype", [torch.float32, torch.bfloat16])
def test_sigmoid_topk_nvfp4_quant_bit_exact(m: int, score_dtype: torch.dtype):
    from flashinfer import fp4_quantize

    device = torch.device("cuda")
    h = 6144
    g = torch.Generator(device=device).manual_seed(
        7000 + m + (1 if score_dtype == torch.float32 else 2)
    )
    scores = torch.randn((m, 256), dtype=score_dtype, device=device, generator=g)
    bias = (
        torch.randn((256,), dtype=torch.float32, device=device, generator=g) * 0.1
    ).contiguous()
    x = (
        torch.randn((m, h), dtype=torch.bfloat16, device=device, generator=g) * 1.5
    ).contiguous()
    x[0, :16] = 0
    global_scale = torch.tensor([1.75], dtype=torch.float32, device=device)

    assert sigmoid_topk_nvfp4_quant.covered(scores, bias, 8, x, global_scale)

    ref_w, ref_i = moe_fused_gate(
        scores,
        bias,
        8,
        scoring_func="sigmoid",
        num_fused_shared_experts=0,
        renormalize=True,
        routed_scaling_factor=2.5,
        apply_routed_scaling_factor_on_output=True,
        aot_gate_numerics=True,
    )
    ref_q_bytes, ref_s_bytes = fp4_quantize(x, global_scale, 16, False, False)
    got_w, got_i, got_q, got_s = sigmoid_topk_nvfp4_quant.sigmoid_topk_nvfp4_quant(
        scores,
        bias,
        x,
        global_scale,
        renormalize=True,
        routed_scaling_factor=2.5,
        apply_scale=True,
    )
    torch.cuda.synchronize()
    assert torch.equal(got_i, ref_i) and torch.equal(got_w, ref_w)
    assert torch.equal(
        got_s.view(torch.uint8), ref_s_bytes.view(torch.uint8).reshape(m, h // 16)
    )
    assert torch.equal(got_q, ref_q_bytes.reshape(m, h // 2))


def test_nvfp4_covered_uint32_overflow_guard(monkeypatch):
    from sglang.kernels.jit.utils.arch import CompileArch

    class _FakeCudaMeta:
        def __init__(self, shape, dtype):
            self.shape, self.dtype = shape, dtype
            self._strides = (shape[1], 1) if len(shape) == 2 else (1,)
            self.is_cuda, self.device, self.ndim = (
                True,
                torch.device("cuda:0"),
                len(shape),
            )

        def stride(self, dim):
            return self._strides[dim]

        def data_ptr(self):
            return 0

        def element_size(self):
            return 2 if self.dtype == torch.bfloat16 else 4

        def numel(self):
            n = 1
            for s in self.shape:
                n *= s
            return n

        def is_contiguous(self):
            return True

    monkeypatch.setattr(
        sigmoid_topk_nvfp4_quant, "is_cuda_sm_at_least", lambda major, device=None: True
    )
    monkeypatch.setattr(
        sigmoid_topk_nvfp4_quant,
        "resolve_compile_arch",
        lambda policy, name="": CompileArch(10, 3, "a"),
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: (10, 3)
    )

    bias = _FakeCudaMeta((256,), torch.float32)
    gs = _FakeCudaMeta((1,), torch.float32)
    assert sigmoid_topk_nvfp4_quant.covered(
        _FakeCudaMeta((256, 256), torch.bfloat16),
        bias,
        8,
        _FakeCudaMeta((256, 268435440), torch.bfloat16),
        gs,
    )
    assert not sigmoid_topk_nvfp4_quant.covered(
        _FakeCudaMeta((256, 256), torch.bfloat16),
        bias,
        8,
        _FakeCudaMeta((256, 268435456), torch.bfloat16),
        gs,
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
