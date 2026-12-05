"""Eligibility, wiring, and CUDA/PDL parity tests for SM90 CuTeDSL router GEMV."""

import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

try:
    import torch

    _HAS_CUDA = torch.cuda.is_available()
except ImportError:
    torch = None
    _HAS_CUDA = False

REPO_ROOT = Path(__file__).resolve().parents[5]
ROUTER_CUTE = (
    REPO_ROOT / "python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py"
)
GEMM_INIT = REPO_ROOT / "python/sglang/kernels/ops/gemm/__init__.py"
MUSE_MODEL = REPO_ROOT / "python/sglang/srt/models/muse_spark.py"


def _load_router_gemv_with_fake_arch(major: int, precision: str = "high"):
    state = {"arch_calls": 0}
    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float16 = "float16"
    fake_torch.Tensor = object
    fake_torch.get_float32_matmul_precision = lambda: precision

    class _FakeArch:
        def is_sm(self, maj, min_ver=None):
            return major == maj and (min_ver is None or min_ver == 0)

    def _get_arch():
        state["arch_calls"] += 1
        return _FakeArch()

    fake_sglang = types.ModuleType("sglang")
    fake_kernels = types.ModuleType("sglang.kernels")
    fake_arch_pkg = types.ModuleType("sglang.kernels.arch")
    fake_arch_pkg.current_arch = _get_arch
    fake_jit = types.ModuleType("sglang.kernels.jit")
    fake_jit_utils = types.ModuleType("sglang.kernels.jit.utils")
    fake_jit_utils.is_arch_support_pdl = lambda: major >= 9

    keys = (
        "torch",
        "sglang",
        "sglang.kernels",
        "sglang.kernels.arch",
        "sglang.kernels.jit",
        "sglang.kernels.jit.utils",
    )
    saved = {k: sys.modules.get(k) for k in keys}
    try:
        sys.modules["torch"] = fake_torch
        sys.modules["sglang"] = fake_sglang
        sys.modules["sglang.kernels"] = fake_kernels
        sys.modules["sglang.kernels.arch"] = fake_arch_pkg
        sys.modules["sglang.kernels.jit"] = fake_jit
        sys.modules["sglang.kernels.jit.utils"] = fake_jit_utils
        spec = importlib.util.spec_from_file_location("_test_router_cute", ROUTER_CUTE)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, fake_torch, state
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class _FakeTensor:
    def __init__(
        self,
        shape,
        dtype,
        *,
        ptr=0,
        stride0=None,
        contiguous=True,
        device="cuda:0",
        is_cuda=True,
    ):
        self.shape = shape
        self.dtype = dtype
        self.is_cuda = is_cuda
        self.device = device
        self._ptr = ptr
        self._stride0 = shape[1] if stride0 is None else stride0
        self._contiguous = contiguous

    def dim(self):
        return len(self.shape)

    def stride(self, dim):
        return self._stride0 if dim == 0 else 1

    def data_ptr(self):
        return self._ptr

    def is_contiguous(self):
        return self._contiguous


def test_gemm_registry_declares_sm90_and_sm10x_for_router_gemv():
    src = GEMM_INIT.read_text(encoding="utf-8")
    ast.parse(src)
    anchor = src.index('"gemm.muse_spark_router_gemv"')
    snippet = src[anchor : anchor + 300]
    assert "spec.CUDA_SM90_ONLY | spec.CUDA_SM10X" in snippet


def test_experts_per_cta_and_sm90_vs_sm100_caps():
    mod, _, _ = _load_router_gemv_with_fake_arch(9)
    fn = mod._experts_per_cta
    assert mod.MAX_TOKENS == 8
    assert mod.MAX_TOKENS_SM90 == 32
    assert mod.MAX_TOKENS_SM90_FP32 == 16
    # SM100 behavior unchanged.
    assert fn(1, 10) == 1
    assert fn(2, 10) == 2
    assert fn(8, 10) == 2
    # SM90 H200 sweep: 1 for T in 2..4, 2 otherwise.
    assert fn(1, 9) == 2
    assert fn(2, 9) == 1
    assert fn(4, 9) == 1
    assert fn(7, 9) == 2
    assert fn(32, 9) == 2


def test_router_gemv_eligibility_sm90_and_sm100_non_regression():
    # CPU input must short-circuit before calling current_arch() (lazy CUDA init).
    mod_cpu, ft_cpu, st_cpu = _load_router_gemv_with_fake_arch(9)
    w_cpu = _FakeTensor((256, 8192), ft_cpu.float32, ptr=64, is_cuda=False)
    x_cpu = _FakeTensor((1, 8192), ft_cpu.float32, ptr=64, is_cuda=False)
    assert mod_cpu.router_gemv_cute_eligible(x_cpu, w_cpu) is False
    assert st_cpu["arch_calls"] == 0

    # SM100 under TF32 ("high"): FP32 T=1 only; BF16 and T>1 rejected.
    mod10, ft10, _ = _load_router_gemv_with_fake_arch(10, precision="high")
    w10 = _FakeTensor((256, 8192), ft10.float32, ptr=64)
    x10_1 = _FakeTensor((1, 8192), ft10.float32, ptr=64)
    x10_2 = _FakeTensor((2, 8192), ft10.float32, ptr=64)
    x10_bf = _FakeTensor((1, 8192), ft10.bfloat16, ptr=64)
    assert mod10.router_gemv_cute_eligible(x10_1, w10) is True
    assert mod10.router_gemv_cute_eligible(x10_2, w10) is False
    assert mod10.router_gemv_cute_eligible(x10_bf, w10) is False

    # SM100 under "highest": FP32 up to MAX_TOKENS (8), M=9 rejected.
    mod10h, ft10h, _ = _load_router_gemv_with_fake_arch(10, precision="highest")
    w10h = _FakeTensor((256, 8192), ft10h.float32, ptr=64)
    assert (
        mod10h.router_gemv_cute_eligible(
            _FakeTensor((8, 8192), ft10h.float32, ptr=64), w10h
        )
        is True
    )
    assert (
        mod10h.router_gemv_cute_eligible(
            _FakeTensor((9, 8192), ft10h.float32, ptr=64), w10h
        )
        is False
    )

    # SM90: BF16 direct up to M=32 (8B aligned), FP32 up to M=16 (16B aligned).
    mod9, ft9, _ = _load_router_gemv_with_fake_arch(9, precision="high")
    w9 = _FakeTensor((256, 8192), ft9.float32, ptr=64)
    assert (
        mod9.router_gemv_cute_eligible(_FakeTensor((32, 8192), ft9.bfloat16, ptr=8), w9)
        is True
    )
    assert (
        mod9.router_gemv_cute_eligible(_FakeTensor((32, 8192), ft9.bfloat16, ptr=4), w9)
        is False
    )
    assert (
        mod9.router_gemv_cute_eligible(_FakeTensor((33, 8192), ft9.bfloat16, ptr=8), w9)
        is False
    )
    assert (
        mod9.router_gemv_cute_eligible(_FakeTensor((16, 8192), ft9.float32, ptr=16), w9)
        is True
    )
    assert (
        mod9.router_gemv_cute_eligible(_FakeTensor((16, 8192), ft9.float32, ptr=8), w9)
        is False
    )
    assert (
        mod9.router_gemv_cute_eligible(_FakeTensor((17, 8192), ft9.float32, ptr=16), w9)
        is False
    )
    assert (
        mod9.router_gemv_cute_eligible(_FakeTensor((1, 8192), ft9.float16, ptr=16), w9)
        is False
    )
    # Misaligned row stride (stride0 % 4 != 0) rejected.
    assert (
        mod9.router_gemv_cute_eligible(
            _FakeTensor((2, 8192), ft9.bfloat16, ptr=16, stride0=8195), w9
        )
        is False
    )

    # SM80: ineligible.
    mod8, ft8, _ = _load_router_gemv_with_fake_arch(8)
    w8 = _FakeTensor((256, 8192), ft8.float32, ptr=64)
    assert (
        mod8.router_gemv_cute_eligible(_FakeTensor((1, 8192), ft8.float32, ptr=64), w8)
        is False
    )


def test_muse_spark_model_direct_cute_router_bypasses_float_cast():
    src = MUSE_MODEL.read_text(encoding="utf-8")
    ast.parse(src)
    assert "direct_cute_router" in src
    assert "router_gemv_cute_eligible(hidden_states, self.gate.weight)" in src
    assert "hidden_states if direct_cute_router else router_input" in src


@pytest.mark.skipif(not _HAS_CUDA, reason="Requires CUDA GPU")
def test_cuda_router_gemv_sm90_bf16_and_fp32_parity():
    from sglang.kernels.arch import current_arch
    from sglang.kernels.ops.gemm.muse_spark_router_gemv_cutedsl import (
        router_gemv_cute,
        router_gemv_cute_eligible,
    )
    from sglang.kernels.ops.moe.muse_spark_routing import FusedMuseSparkRouting

    arch = current_arch()
    if not arch.is_sm(9):
        pytest.skip("SM90-specific BF16 direct parity check")

    dev = torch.device("cuda:0")
    E, K = 256, 8192
    torch.manual_seed(2026)
    w = (torch.randn(E, K, device=dev, dtype=torch.float32) * 0.02).contiguous()
    ebias = torch.randn(E, device=dev, dtype=torch.float32) * 0.02
    rop = FusedMuseSparkRouting(
        expert_bias=ebias, route_scale=1.0, router_score_division_eps=1e-6
    ).to(dev)

    for M in (1, 2, 4, 7, 8, 12, 16, 24, 28, 32):
        x_bf16 = (
            torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.1
        ).contiguous()
        x_fp32 = x_bf16.float()
        assert router_gemv_cute_eligible(x_bf16, w) is True
        # FP64 reference avoids TF32 precision sensitivity in global torch state.
        ref = (x_fp32.double() @ w.double().t()).float()
        _, ref_ids = rop.forward_native(x_bf16, ref, 8, True)

        out_bf16 = router_gemv_cute(x_bf16, w, use_pdl=True)
        err_bf16 = float((out_bf16 - ref).abs().max().item())
        assert err_bf16 <= 1e-4, f"M={M} BF16 max_err={err_bf16}"
        _, got_ids = rop.forward_native(x_bf16, out_bf16, 8, True)
        assert torch.equal(got_ids, ref_ids), f"M={M} top-8 mismatch (BF16)"

        if M <= 16:
            assert router_gemv_cute_eligible(x_fp32, w) is True
            out_fp32 = router_gemv_cute(x_fp32, w, use_pdl=True)
            err_fp32 = float((out_fp32 - ref).abs().max().item())
            assert err_fp32 <= 1e-4, f"M={M} FP32 max_err={err_fp32}"
        else:
            assert router_gemv_cute_eligible(x_fp32, w) is False

    x_over = torch.randn(33, K, device=dev, dtype=torch.bfloat16).contiguous()
    assert router_gemv_cute_eligible(x_over, w) is False


@pytest.mark.skipif(not _HAS_CUDA, reason="Requires CUDA GPU")
def test_cuda_router_gemv_100_iter_pdl_stress():
    from sglang.kernels.arch import current_arch
    from sglang.kernels.ops.gemm.muse_spark_router_gemv_cutedsl import (
        router_gemv_cute,
        router_gemv_cute_eligible,
    )
    from sglang.kernels.ops.moe.muse_spark_routing import FusedMuseSparkRouting

    arch = current_arch()
    is_sm90 = arch.is_sm(9)
    is_sm100 = arch.is_sm(10)
    if not (is_sm90 or is_sm100):
        pytest.skip("PDL router GEMV stress test requires SM90 or SM100")

    dev = torch.device("cuda:0")
    E, K = 256, 8192
    w = (torch.randn(E, K, device=dev, dtype=torch.float32) * 0.02).contiguous()
    ebias = torch.randn(E, device=dev, dtype=torch.float32) * 0.02
    rop = FusedMuseSparkRouting(
        expert_bias=ebias, route_scale=1.0, router_score_division_eps=1e-6
    ).to(dev)

    checked = 0
    if is_sm90:
        cases = [(M, torch.bfloat16) for M in (1, 8, 16, 32)] + [
            (M, torch.float32) for M in (1, 16)
        ]
    else:
        cases = [(1, torch.float32), (8, torch.float32)]

    prev_prec = torch.get_float32_matmul_precision()
    if is_sm100:
        torch.set_float32_matmul_precision("highest")
    try:
        for M, dt in cases:
            for _ in range(100):
                x = (torch.randn(M, K, device=dev, dtype=dt) * 0.1).contiguous()
                assert router_gemv_cute_eligible(x, w) is True
                sc_ref, id_ref = rop(x, router_gemv_cute(x, w, use_pdl=False), 8, True)
                sc_pdl, id_pdl = rop(x, router_gemv_cute(x, w, use_pdl=True), 8, True)
                assert torch.equal(id_ref, id_pdl) and torch.equal(sc_ref, sc_pdl)
                checked += 1
    finally:
        if is_sm100:
            torch.set_float32_matmul_precision(prev_prec)
    assert checked > 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
