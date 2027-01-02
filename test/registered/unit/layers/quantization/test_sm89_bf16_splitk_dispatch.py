# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for SM89 BF16 Split-K GEMM heuristics, guards, and dispatch."""

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import sglang.kernels as K
import sglang.srt.layers.quantization.unquant as unquant
from sglang.kernels import KernelBackend, PlatformInfo
from sglang.kernels.ops.gemm.sm89_bf16_splitk_gemm import (
    _BLOCK_K,
    MAX_M,
    MAX_MN,
    MAX_N,
    MIN_K,
    MIN_M,
    MIN_N,
    select_sm89_block_n,
    select_sm89_split_k,
    use_sm89_bf16_splitk_gemm,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeCudaTensor:
    """Minimal tensor-like stand-in for testing operand guards without a GPU."""

    def __init__(
        self,
        shape,
        *,
        dtype=torch.bfloat16,
        device="cuda:0",
        strides=None,
        contiguous=True,
        requires_grad=False,
    ):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = device
        self.is_cuda = str(device).startswith("cuda")
        self.requires_grad = requires_grad
        if strides is None:
            strides = []
            acc = 1
            for dim in reversed(self.shape):
                strides.append(acc)
                acc *= dim
            strides.reverse()
        self._strides = tuple(strides)
        self._contiguous = contiguous

    def dim(self):
        return self.ndim

    def stride(self, dim=None):
        return self._strides if dim is None else self._strides[dim]

    def is_contiguous(self):
        return self._contiguous

    def numel(self):
        total = 1
        for dim in self.shape:
            total *= dim
        return total


@pytest.mark.parametrize(
    "n, expected",
    [
        (1, 16),
        (15, 16),
        (16, 16),
        (17, 32),
        (24, 32),
        (32, 32),
        (33, 64),
        (64, 64),
        (96, 64),
        (128, 64),
    ],
)
def test_select_sm89_block_n(n, expected):
    assert select_sm89_block_n(n) == expected


@pytest.mark.parametrize("num_sms", [58, 128, 142])
@pytest.mark.parametrize("n", [16, 24, 32, 48, 64, 96, 128])
@pytest.mark.parametrize("k", [1024, 1537, 2048, 4096, 5120, 8192])
def test_select_sm89_split_k_balanced_and_bounded(num_sms, n, k):
    total_k_blocks = (k + _BLOCK_K - 1) // _BLOCK_K
    split_k = select_sm89_split_k(n, k, num_sms)
    assert 1 <= split_k <= total_k_blocks
    k_blocks_per_split = (total_k_blocks + split_k - 1) // split_k
    assert (total_k_blocks + k_blocks_per_split - 1) // k_blocks_per_split == split_k


def test_select_sm89_split_k_scales_with_sm_count():
    l4_splits = select_sm89_split_k(24, 5120, 58)
    rtx4090_splits = select_sm89_split_k(24, 5120, 128)
    assert l4_splits < rtx4090_splits
    assert rtx4090_splits == 40


def test_use_sm89_bf16_splitk_gemm_boundaries():
    x_ok = _FakeCudaTensor((8, 2048))
    w_ok = _FakeCudaTensor((24, 2048))
    b_ok = _FakeCudaTensor((24,))
    assert use_sm89_bf16_splitk_gemm(x_ok, w_ok)
    assert use_sm89_bf16_splitk_gemm(x_ok, w_ok, b_ok)

    # Strided 2D row views with unit inner stride are supported.
    assert use_sm89_bf16_splitk_gemm(
        _FakeCudaTensor((8, 2048), strides=(4096, 1), contiguous=False),
        _FakeCudaTensor((24, 2048), strides=(4096, 1), contiguous=False),
    )
    # Contiguous 3D input is supported; non-contiguous 3D is rejected.
    assert use_sm89_bf16_splitk_gemm(_FakeCudaTensor((2, 4, 2048)), w_ok)
    assert not use_sm89_bf16_splitk_gemm(
        _FakeCudaTensor((2, 4, 2048), contiguous=False), w_ok
    )

    # Exact regime bounds: MIN_M <= M <= MAX_M, MIN_N <= N <= MAX_N, M*N <= MAX_MN, K >= MIN_K.
    assert use_sm89_bf16_splitk_gemm(
        _FakeCudaTensor((MIN_M, MIN_K)), _FakeCudaTensor((MIN_N, MIN_K))
    )
    assert use_sm89_bf16_splitk_gemm(
        _FakeCudaTensor((MIN_M, MIN_K)), _FakeCudaTensor((MAX_N, MIN_K))
    )
    assert not use_sm89_bf16_splitk_gemm(
        _FakeCudaTensor((4, MIN_K)), _FakeCudaTensor((1, MIN_K))
    )  # shared_expert_gate N=1 uses cuBLAS GEMV
    assert not use_sm89_bf16_splitk_gemm(
        _FakeCudaTensor((4, MIN_K)), _FakeCudaTensor((MIN_N - 1, MIN_K))
    )
    assert use_sm89_bf16_splitk_gemm(
        _FakeCudaTensor((MAX_M, MIN_K)), _FakeCudaTensor((32, MIN_K))
    )  # 16 * 32 == MAX_MN (512)
    assert use_sm89_bf16_splitk_gemm(
        _FakeCudaTensor((4, MIN_K)), _FakeCudaTensor((MAX_N, MIN_K))
    )  # 4 * 128 == MAX_MN (512)
    assert not use_sm89_bf16_splitk_gemm(
        _FakeCudaTensor((MIN_M - 1, MIN_K)), _FakeCudaTensor((16, MIN_K))
    )
    assert not use_sm89_bf16_splitk_gemm(
        _FakeCudaTensor((MAX_M + 1, MIN_K)), _FakeCudaTensor((16, MIN_K))
    )
    assert not use_sm89_bf16_splitk_gemm(
        _FakeCudaTensor((MAX_M, MIN_K)), _FakeCudaTensor((33, MIN_K))
    )  # 16 * 33 == 528 > MAX_MN
    assert not use_sm89_bf16_splitk_gemm(
        _FakeCudaTensor((5, MIN_K)), _FakeCudaTensor((MAX_N, MIN_K))
    )  # 5 * 128 == 640 > MAX_MN
    assert not use_sm89_bf16_splitk_gemm(
        _FakeCudaTensor((2, MIN_K)), _FakeCudaTensor((MAX_N + 1, MIN_K))
    )
    assert not use_sm89_bf16_splitk_gemm(
        _FakeCudaTensor((4, MIN_K - 1)), _FakeCudaTensor((16, MIN_K - 1))
    )
    assert MAX_MN == 512

    # Reject CPU tensors, wrong dtypes, mismatched devices/K, non-unit inner stride, bad bias.
    assert not use_sm89_bf16_splitk_gemm(
        torch.zeros((4, 2048), dtype=torch.bfloat16),
        torch.zeros((16, 2048), dtype=torch.bfloat16),
    )
    assert not use_sm89_bf16_splitk_gemm(
        _FakeCudaTensor((4, 2048), dtype=torch.float16), w_ok
    )
    assert not use_sm89_bf16_splitk_gemm(
        x_ok, _FakeCudaTensor((24, 2048), device="cuda:1")
    )
    assert not use_sm89_bf16_splitk_gemm(
        _FakeCudaTensor((8, 2048), strides=(1, 8), contiguous=False), w_ok
    )
    assert not use_sm89_bf16_splitk_gemm(
        x_ok, _FakeCudaTensor((24, 2048), strides=(1, 24), contiguous=False)
    )
    assert not use_sm89_bf16_splitk_gemm(
        x_ok, w_ok, _FakeCudaTensor((24,), dtype=torch.float32)
    )
    assert not use_sm89_bf16_splitk_gemm(
        x_ok, w_ok, _FakeCudaTensor((24,), strides=(2,), contiguous=False)
    )
    assert not use_sm89_bf16_splitk_gemm(x_ok, w_ok, _FakeCudaTensor((16,)))


@pytest.mark.parametrize(
    "backend_str, is_cuda, device_sm, deterministic, expected",
    [
        ("auto", True, 89, False, True),
        ("torch", True, 89, False, False),
        ("auto", True, 89, True, False),
        ("auto", False, 89, False, False),
        ("auto", True, 80, False, False),
        ("auto", True, 90, False, False),
        ("auto", True, 120, False, False),
    ],
)
def test_initialize_bf16_gemm_config_sm89_gating(
    monkeypatch, backend_str, is_cuda, device_sm, deterministic, expected
):
    fake_exec = SimpleNamespace(
        kernel=SimpleNamespace(
            bf16_gemm_backend=backend_str, disable_flashinfer_autotune=True
        ),
        deterministic=SimpleNamespace(enable_deterministic_inference=deterministic),
    )
    fake_platform = SimpleNamespace(
        is_sm90=(device_sm == 90),
        is_sm100=(device_sm == 100),
        is_sm120=(device_sm == 120),
        device_sm=device_sm,
    )
    monkeypatch.setattr(unquant, "get_exec", lambda: fake_exec)
    monkeypatch.setattr(unquant, "get_platform", lambda: fake_platform)
    monkeypatch.setattr(unquant, "_is_cuda", is_cuda)
    monkeypatch.setattr(unquant, "_is_gfx95", False)

    saved = (
        unquant._BF16_GEMM_BACKEND,
        unquant._sm89_bf16_splitk_gemm,
        unquant._use_sm89_bf16_splitk_gemm,
        unquant._sm12x_bf16_gemv,
        unquant._use_sm12x_bf16_gemv,
        unquant._b12x_bf16_gemv,
        unquant._sm120_qwen_request_rows,
    )
    try:
        unquant.initialize_bf16_gemm_config()
        assert (unquant._sm89_bf16_splitk_gemm is not None) is expected
        assert (unquant._use_sm89_bf16_splitk_gemm is not None) is expected
    finally:
        (
            unquant._BF16_GEMM_BACKEND,
            unquant._sm89_bf16_splitk_gemm,
            unquant._use_sm89_bf16_splitk_gemm,
            unquant._sm12x_bf16_gemv,
            unquant._use_sm12x_bf16_gemv,
            unquant._b12x_bf16_gemv,
            unquant._sm120_qwen_request_rows,
        ) = saved


def test_unquant_apply_apply_into_and_addend_dispatch(monkeypatch):
    calls = []

    def fake_kernel(x, weight, bias=None, *, out=None):
        calls.append(("sm89", tuple(x.shape), bias is not None, out is not None))
        res = F.linear(x, weight, bias)
        if out is not None:
            out.copy_(res)
            return out
        return res

    monkeypatch.setattr(unquant, "_BF16_GEMM_BACKEND", unquant.Bf16GemmBackend.AUTO)
    monkeypatch.setattr(unquant, "_is_cuda", True)
    monkeypatch.setattr(unquant, "_use_aiter", False)
    monkeypatch.setattr(unquant, "_sm120_qwen_request_rows", 0)
    monkeypatch.setattr(unquant, "_sm12x_bf16_gemv", None)
    monkeypatch.setattr(unquant, "_sm89_bf16_splitk_gemm", fake_kernel)
    monkeypatch.setattr(
        unquant, "_use_sm89_bf16_splitk_gemm", lambda x, w, b=None: True
    )

    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.randn((24, 1024), dtype=torch.bfloat16) * 0.02, requires_grad=False
    )
    bias = torch.randn(24, dtype=torch.bfloat16)
    x = torch.randn((8, 1024), dtype=torch.bfloat16)
    method = unquant.UnquantizedLinearMethod()

    # Eager execution bypasses SM89 split-K to avoid 2-stage Triton launch overhead.
    monkeypatch.setattr(unquant, "get_is_capture_mode", lambda: False)
    monkeypatch.setattr(unquant, "is_in_prefill_graph_scope", lambda: False)
    method.apply(layer, x, bias)
    method.apply_into(layer, x, torch.empty((8, 24), dtype=torch.bfloat16))
    with monkeypatch.context() as mp:
        mp.setattr(unquant, "_can_accumulate_into_addend", lambda **kw: True)
        method.apply_with_addend(layer, x, torch.randn((8, 24), dtype=torch.bfloat16))
    assert calls == []

    # Prefill graph scope also enables SM89 split-K dispatch.
    with monkeypatch.context() as mp:
        mp.setattr(unquant, "is_in_prefill_graph_scope", lambda: True)
        y_prefill = method.apply(layer, x, bias)
        torch.testing.assert_close(y_prefill, F.linear(x, layer.weight, bias))
    assert calls == [("sm89", (8, 1024), True, False)]

    # CUDA graph capture mode routes apply to SM89 split-K when eligible.
    calls.clear()
    monkeypatch.setattr(unquant, "get_is_capture_mode", lambda: True)
    y = method.apply(layer, x, bias)
    assert calls == [("sm89", (8, 1024), True, False)]
    torch.testing.assert_close(y, F.linear(x, layer.weight, bias))

    # Guard rails: MoE router, torch.compile, batch-invariant mode, and requires_grad bypass SM89.
    calls.clear()
    router = torch.nn.Module()
    router.weight = layer.weight
    router.is_moe_router = True
    method.apply(router, x, bias)
    method.apply_into(router, x, torch.empty((8, 24), dtype=torch.bfloat16))
    with monkeypatch.context() as mp:
        mp.setattr(unquant, "_can_accumulate_into_addend", lambda **kw: True)
        method.apply_with_addend(router, x, torch.randn((8, 24), dtype=torch.bfloat16))
    with monkeypatch.context() as mp:
        mp.setattr(torch.compiler, "is_compiling", lambda: True)
        method.apply(layer, x, bias)
    with monkeypatch.context() as mp:
        mp.setattr(unquant, "is_batch_invariant_mode_enabled", lambda: True)
        method.apply(layer, x, bias)
    method.apply(layer, x.clone().requires_grad_(True), bias)
    assert calls == []

    # apply_into writes via out= when output strides do not overlap, then adds bias.
    calls.clear()
    out_buf = torch.empty((8, 24), dtype=torch.bfloat16)
    y_into = method.apply_into(layer, x, out_buf, bias)
    assert y_into is out_buf
    assert calls == [("sm89", (8, 1024), False, True)]
    torch.testing.assert_close(y_into, F.linear(x, layer.weight) + bias)

    # Overlapping output row stride falls back to torch.mm.
    calls.clear()
    backing = torch.empty((8, 24), dtype=torch.bfloat16)
    overlap_out = backing.as_strided((8, 24), (1, 1))
    with monkeypatch.context() as mp:
        mm_calls = []
        orig_mm = torch.mm

        def spy_mm(a, b, *, out=None):
            mm_calls.append(True)
            return orig_mm(a, b, out=out)

        mp.setattr(torch, "mm", spy_mm)
        method.apply_into(layer, x, overlap_out)
    assert calls == []
    assert mm_calls == [True]

    # apply_with_addend routes through _bf16_gemm_dispatch_impl without mutating addend.
    calls.clear()
    addend = torch.randn((8, 24), dtype=torch.bfloat16)
    addend_before = addend.clone()
    with monkeypatch.context() as mp:
        mp.setattr(unquant, "_can_accumulate_into_addend", lambda **kw: True)
        y_add = method.apply_with_addend(layer, x, addend)
    assert calls == [("sm89", (8, 1024), False, False)]
    assert y_add.data_ptr() != addend.data_ptr()
    assert torch.equal(addend, addend_before)
    torch.testing.assert_close(y_add, F.linear(x, layer.weight) + addend_before)


@pytest.mark.parametrize(
    "sm, expected",
    [
        ((8, 0), False),
        ((8, 6), False),
        ((8, 9), True),
        ((9, 0), False),
        ((12, 0), False),
    ],
)
def test_kernel_registry_sm89_capability(sm, expected):
    spec = K.registry.get_backend("gemm.sm89_bf16_splitk_gemm", KernelBackend.TRITON)
    platform = PlatformInfo(
        device_type="cuda", cuda_arch_major=sm[0], cuda_arch_minor=sm[1]
    )
    assert K.capabilities_satisfied(spec.capabilities, platform) is expected
    assert not K.capabilities_satisfied(
        spec.capabilities, PlatformInfo(device_type="cpu")
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
