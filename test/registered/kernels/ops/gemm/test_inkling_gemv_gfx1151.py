"""Inkling decode dense GEMV: bf16 accuracy, row count, and gfx115 dispatch."""

import pytest
import torch

from sglang.kernels.ops.gemm import inkling_gemv_gfx1151 as gemv
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: this split-K schedule is tuned and measured on gfx1151
register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_hip(),
    reason="Requires a ROCm GPU",
)


@pytest.mark.parametrize("m", [1, 2, 3])
@pytest.mark.parametrize("n,k", [(8600, 2304), (2304, 3072)])
def test_gemv_matches_torch_and_repeats(n, k, m):
    torch.manual_seed(n + k + m)
    weight = (torch.randn(n, k, device="cuda") * 0.02).bfloat16()
    x = (torch.randn(m, k, device="cuda") * 0.02).bfloat16()
    out = gemv.gemv(x, weight)
    ref = torch.nn.functional.linear(x, weight)
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-4, rtol=0.01)
    assert torch.equal(out, gemv.gemv(x, weight))


def test_applies_shape_dtype_and_disable(monkeypatch):
    x = torch.randn(1, 2304, device="cuda", dtype=torch.bfloat16)
    weight = torch.empty(8600, 2304, device="cuda", dtype=torch.bfloat16)
    monkeypatch.setattr(gemv, "use_gfx115_kernels", lambda: True)
    monkeypatch.setattr(gemv, "_is_gfx1151", lambda: True)
    assert gemv.applies(x, weight)
    assert gemv.applies(x.repeat(3, 1), weight)
    assert not gemv.applies(x.repeat(4, 1), weight)
    assert not gemv.applies(x.float(), weight)
    assert not gemv.applies(x, weight.float())
    assert not gemv.applies(x, weight[:-1])
    assert not gemv.applies(x[:, :-1], weight)
    assert not gemv.applies(x.requires_grad_(), weight)
    x.requires_grad_(False)
    assert not gemv.applies(x, weight.requires_grad_())
    weight.requires_grad_(False)
    assert not gemv.applies(x.cpu(), weight)
    monkeypatch.setattr(gemv, "_is_gfx1151", lambda: False)
    assert not gemv.applies(x, weight)
    monkeypatch.setattr(gemv, "_is_gfx1151", lambda: True)
    monkeypatch.setattr(gemv, "use_gfx115_kernels", lambda: False)
    assert not gemv.applies(x, weight)


def test_apply_dispatch_and_unpublished_exec(monkeypatch):
    from types import SimpleNamespace

    from sglang.srt.layers.quantization import unquant

    x = torch.randn(1, 2304, device="cuda", dtype=torch.bfloat16)
    weight = torch.nn.Parameter(
        torch.randn(8600, 2304, device="cuda", dtype=torch.bfloat16) * 0.02,
        requires_grad=False,
    )
    layer = SimpleNamespace(weight=weight)
    method = unquant.UnquantizedLinearMethod()
    monkeypatch.setattr(unquant, "_is_gfx115", True)
    monkeypatch.setattr(unquant, "is_batch_invariant_mode_enabled", lambda: False)
    backend = SimpleNamespace(
        is_auto=lambda: True,
        is_cutedsl=lambda: False,
        is_gemv=lambda: False,
    )
    monkeypatch.setattr(unquant, "get_bf16_gemm_backend", lambda: backend)
    monkeypatch.setattr(gemv, "use_gfx115_kernels", lambda: True)
    monkeypatch.setattr(gemv, "_is_gfx1151", lambda: True)
    published = SimpleNamespace(is_config_namespace_published=lambda name: False)
    monkeypatch.setattr(unquant, "get_context", lambda: published)
    original_gemv = gemv.gemv
    optimized_calls = 0

    def counted_gemv(*args, **kwargs):
        nonlocal optimized_calls
        optimized_calls += 1
        return original_gemv(*args, **kwargs)

    monkeypatch.setattr(gemv, "gemv", counted_gemv)

    called = False

    def fail_get_exec():
        nonlocal called
        called = True
        raise AssertionError("unpublished exec must not be read")

    monkeypatch.setattr(unquant, "get_exec", fail_get_exec)
    out = method.apply(layer, x)
    ref = torch.nn.functional.linear(x, weight)
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-4, rtol=0.01)
    assert optimized_calls == 1
    assert not called


def test_padded_weight_and_graph_replay(monkeypatch):
    from sglang.srt.layers.quantization import unquant

    monkeypatch.setattr(unquant, "_is_gfx115", True)
    maybe_pad_weight_for_gfx115 = unquant.maybe_pad_weight_for_gfx115
    weight = torch.randn(2304, 3072, device="cuda", dtype=torch.bfloat16) * 0.02
    padded = maybe_pad_weight_for_gfx115(weight)
    assert padded.shape == weight.shape
    assert padded.stride(0) == 3136

    static_x = torch.empty(2, 3072, device="cuda", dtype=torch.bfloat16)
    static_out = torch.empty(2, 2304, device="cuda", dtype=torch.bfloat16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out.copy_(gemv.gemv(static_x, padded))
    for scale in (0.02, 0.5, 1.0):
        static_x.copy_(torch.randn_like(static_x) * scale)
        graph.replay()
        ref = torch.nn.functional.linear(static_x, padded)
        torch.testing.assert_close(
            static_out.float(), ref.float(), atol=2e-4, rtol=0.01
        )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
