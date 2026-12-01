"""PPU BF16 router GEMM dispatch, numerics and DEP8 local shapes."""

from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")
# backend-specific: PPU DeepGEMM router dispatch and its shape boundaries.
register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.fixture(autouse=True)
def runtime_context(monkeypatch):
    from sglang.srt.layers.deep_gemm_wrapper import compile_utils

    monkeypatch.setattr(compile_utils, "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", False)
    with get_context().override_server_args(model_path="dummy"):
        yield


def test_numerical_fixture_disables_bulk_precompile():
    from sglang.srt.layers.deep_gemm_wrapper import compile_utils

    assert not compile_utils._ENABLE_JIT_DEEPGEMM_PRECOMPILE


def _check_router_dispatch(rows):
    from sglang.srt.layers.quantization import unquant as u

    torch.manual_seed(81)
    x = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(512, 2560, device="cuda", dtype=torch.bfloat16)
    layer = NS(weight=weight, _ppu_decode_small_bf16=True)
    method = u.UnquantizedLinearMethod()
    with patch.object(u, "get_bf16_gemm_backend", return_value=u.Bf16GemmBackend.AUTO):
        before = dict(u._ppu_bf16_dense_stats())
        actual = method.apply(layer, x)
        after = dict(u._ppu_bf16_dense_stats())
        fast = u._is_ppu and u._PPU_BF16_DENSE_DEVICE_SM == 89 and 2 <= rows <= 32
        assert after["hit"] - before["hit"] == int(fast)
        assert after["error"] == before["error"]
        eager = torch.nn.functional.linear(x, weight)
        if not fast:
            assert torch.equal(actual, eager)
        else:
            ref = x.float() @ weight.float().T
            assert (
                torch.linalg.vector_norm(actual.float() - ref)
                / torch.linalg.vector_norm(ref)
                < 0.005
            )
        bias = torch.randn(512, device="cuda", dtype=torch.bfloat16)
        assert torch.equal(
            method.apply(layer, x, bias), torch.nn.functional.linear(x, weight, bias)
        )
        with patch.object(u, "is_batch_invariant_mode_enabled", return_value=True):
            assert torch.equal(method.apply(layer, x), eager)
        with (
            patch.object(
                u, "get_bf16_gemm_backend", return_value=u.Bf16GemmBackend.TORCH
            ),
            patch.object(u, "_ppu_bf16_dense_enabled", return_value=False),
            patch.object(
                u,
                "_ppu_bf16_dense_linear",
                side_effect=AssertionError("explicit torch backend bypassed"),
            ),
        ):
            assert torch.equal(method.apply(layer, x), eager)


@cuda
@pytest.mark.parametrize("rows", [0, 1, 21, 33, 64])
def test_router_dispatch_boundaries_and_fallbacks(rows):
    _check_router_dispatch(rows)


@cuda
@pytest.mark.parametrize("concurrency", [8, 16, 32, 64])
@pytest.mark.parametrize("queries", [1, 3, 4])
def test_dep8_local_router_shapes(concurrency, queries):
    # Balanced DP8 shards: decode has one row per request; target verify has
    # three/four. This tests each local GEMM, not distributed communication.
    _check_router_dispatch(concurrency // 8 * queries)


@cuda
def test_generic_bf16_dense_retains_existing_custom_op():
    from sglang.srt.layers.quantization import unquant as u

    x = torch.randn(8, 2560, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(512, 2560, device="cuda", dtype=torch.bfloat16)

    def gemm(a, b, out):
        out.copy_(a @ b.T)

    with (
        patch.object(u, "_ppu_gemm_nt_bf16", side_effect=gemm) as original,
        patch.object(
            u,
            "_ppu_decode_router_gemm_nt_bf16",
            side_effect=AssertionError("router op used by generic layer"),
        ),
    ):
        actual = u._ppu_bf16_dense_linear(x, w)
    assert original.call_count == 1
    assert torch.equal(actual, x @ w.T)


@cuda
def test_compiling_router_keeps_the_torch_fallback():
    """A layer opt-in must not bypass the existing compile/export fallback."""
    from sglang.srt.layers.quantization import unquant as u

    x = torch.randn(3, 2560, device="cuda", dtype=torch.bfloat16)
    layer = NS(
        weight=torch.randn(512, 2560, device="cuda", dtype=x.dtype),
        _ppu_decode_small_bf16=True,
    )
    with (
        patch.object(u, "_PPU_BF16_DENSE_DEVICE_SM", 89),
        patch.object(u.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
        patch.object(u, "get_bf16_gemm_backend", return_value=u.Bf16GemmBackend.AUTO),
        patch.object(torch.compiler, "is_compiling", return_value=True),
        patch.object(
            u, "_ppu_bf16_dense_linear", side_effect=AssertionError("eager-only route")
        ),
    ):
        actual = u.UnquantizedLinearMethod().apply(layer, x)
    assert torch.equal(actual, torch.nn.functional.linear(x, layer.weight))


@cuda
def test_router_uses_the_configured_precompile_hook():
    """The router retains the hook but warms only its eligible 2-32 row shapes."""
    from sglang.srt.layers.deep_gemm_wrapper import compile_utils
    from sglang.srt.layers.quantization import unquant as u

    if not u._is_ppu:
        pytest.skip("requires PPU DeepGEMM")
    x = torch.randn(3, 2560, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(512, 2560, device="cuda", dtype=x.dtype)
    actual = torch.empty(3, 512, device="cuda", dtype=x.dtype)
    shapes = []
    with patch.object(
        compile_utils,
        "_maybe_compile_deep_gemm_one_type_all",
        side_effect=lambda *args, **kwargs: shapes.append((args, kwargs)),
    ):
        u._ppu_decode_router_gemm_nt_bf16(x, weight, actual)
    assert shapes == [
        (
            (compile_utils.DeepGemmKernelType.GEMM_NT_BF16BF16BF16, 512, 2560, 1),
            {"m_list": tuple(range(2, 33))},
        )
    ]
    reference = x.float() @ weight.float().T
    assert (
        torch.linalg.vector_norm(actual.float() - reference)
        / torch.linalg.vector_norm(reference)
        < 0.005
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
