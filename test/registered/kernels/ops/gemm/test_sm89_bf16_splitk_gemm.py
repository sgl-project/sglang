# SPDX-License-Identifier: Apache-2.0
"""CUDA parity, layout, special-value, and CUDA-graph tests for SM89 BF16 Split-K GEMM."""

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import sglang.srt.layers.quantization.unquant as unquant
from sglang.kernels.ops.gemm.sm89_bf16_splitk_gemm import (
    sm89_bf16_splitk_gemm,
    use_sm89_bf16_splitk_gemm,
)
from sglang.multimodal_gen.test.quality_tier_admission import (
    assert_error_no_worse_than_reference,
    assert_special_values_match,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

if not (torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)):
    pytest.skip("BF16 Tensor Core GPU (SM80+) required", allow_module_level=True)


def _make_inputs(m, n, k, *, seed=42, with_bias=False):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16, generator=gen)
    w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16, generator=gen) / k**0.5
    bias = (
        torch.randn((n,), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.1
        if with_bias
        else None
    )
    return x, w, bias


@pytest.mark.parametrize(
    "m, n, k",
    [
        (4, 4, 2048),
        (8, 8, 5120),
        (2, 16, 2048),
        (4, 24, 5120),
        (8, 24, 5120),
        (16, 24, 5120),
        (8, 32, 4096),
        (16, 32, 2048),
        (8, 64, 2048),
        (4, 128, 2048),
        (7, 17, 1537),  # non-power-of-2 N and unaligned K
    ],
)
@pytest.mark.parametrize("with_bias", [False, True])
@torch.inference_mode()
def test_precision_parity_and_determinism(m, n, k, with_bias):
    # Pool enough output elements (>=256) so small (2, 16) outputs do not fail
    # the mean-bias check from 32-sample variance.
    trials = max(1, (256 + m * n - 1) // (m * n))
    refs, baselines, cands = [], [], []
    for trial in range(trials):
        x, w, bias = _make_inputs(
            m, n, k, seed=m * 1000 + n * 10 + k + trial * 97, with_bias=with_bias
        )
        assert use_sm89_bf16_splitk_gemm(x, w, bias)

        out1 = sm89_bf16_splitk_gemm(x, w, bias)
        out2 = sm89_bf16_splitk_gemm(x, w, bias)
        assert out1.shape == (m, n) and out1.dtype == torch.bfloat16
        assert torch.equal(out1, out2)

        refs.append(
            F.linear(x.double(), w.double(), None if bias is None else bias.double())
        )
        baselines.append(F.linear(x, w, bias))
        cands.append(out1)

    assert_error_no_worse_than_reference(
        reference_fp64=torch.cat(refs, dim=0),
        baseline=torch.cat(baselines, dim=0),
        candidate=torch.cat(cands, dim=0),
    )


@torch.inference_mode()
def test_strided_3d_and_out_views_preserve_siblings():
    x_parent = torch.randn((8, 4096), device="cuda", dtype=torch.bfloat16)
    w_parent = torch.randn((24, 4096), device="cuda", dtype=torch.bfloat16) / 64.0
    x = x_parent[:, :2048]
    w = w_parent[:, :2048]
    assert not x.is_contiguous() and not w.is_contiguous()
    assert use_sm89_bf16_splitk_gemm(x, w)

    out_parent = torch.full((8, 64), 3.25, device="cuda", dtype=torch.bfloat16)
    sibling_before = out_parent[:, 24:].clone()
    out_view = out_parent[:, :24]
    returned = sm89_bf16_splitk_gemm(x, w, out=out_view)
    assert returned is out_view
    assert torch.equal(out_parent[:, 24:], sibling_before)
    assert_error_no_worse_than_reference(
        reference_fp64=F.linear(x.double(), w.double()),
        baseline=F.linear(x, w),
        candidate=out_view,
    )

    # Broadcast 2D input (stride 0 on rows) and contiguous 3D input.
    x_bcast = x_parent[:1, :2048].expand(4, 2048)
    assert use_sm89_bf16_splitk_gemm(x_bcast, w)
    out_bcast = sm89_bf16_splitk_gemm(x_bcast, w)
    torch.testing.assert_close(out_bcast, F.linear(x_bcast, w), atol=2e-2, rtol=1.6e-2)

    x_3d = torch.randn((2, 4, 2048), device="cuda", dtype=torch.bfloat16)
    out_3d = sm89_bf16_splitk_gemm(x_3d, w)
    assert out_3d.shape == (2, 4, 24)
    torch.testing.assert_close(out_3d, F.linear(x_3d, w), atol=2e-2, rtol=1.6e-2)

    # Stage-1 completes into partials before stage-2 writes out, so out aliasing x is safe.
    x_alias = x.clone()
    ref_alias = F.linear(x_alias, w)
    out_alias = x_alias[:, :24]
    assert sm89_bf16_splitk_gemm(x_alias, w, out=out_alias) is out_alias
    torch.testing.assert_close(out_alias, ref_alias, atol=2e-2, rtol=1.6e-2)

    # Overlapping out rows must be rejected.
    bad_out = torch.empty((8, 24), device="cuda", dtype=torch.bfloat16).as_strided(
        (8, 24), (1, 1)
    )
    with pytest.raises(ValueError, match="overlaps"):
        sm89_bf16_splitk_gemm(x, w, out=bad_out)


@torch.inference_mode()
def test_nan_inf_and_zero_propagation():
    x, w, _ = _make_inputs(8, 24, 2048, seed=7)
    x[0, 0] = float("inf")
    x[1, 0] = -float("inf")
    x[2].zero_()
    x[3, 3] = float("nan")
    w[0, 1] = float("nan")
    assert_special_values_match(
        baseline=F.linear,
        candidate=sm89_bf16_splitk_gemm,
        cases={"special_values": (x, w)},
    )


@torch.inference_mode()
def test_cuda_graphs_replay_independently():
    capture_stream = torch.cuda.Stream()
    states = []
    with torch.cuda.stream(capture_stream):
        for idx in range(2):
            x, w, bias = _make_inputs(8, 24, 5120, seed=100 + idx, with_bias=True)
            # Warmup Triton JIT compilation outside graph capture.
            sm89_bf16_splitk_gemm(x, w, bias)
            capture_stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                out = sm89_bf16_splitk_gemm(x, w, bias)
            states.append((torch.cuda.Stream(), graph, x, w, bias, out))

    for step in range(3):
        for idx, (stream, graph, x, w, bias, out) in enumerate(states):
            stream.wait_stream(capture_stream)
            with torch.cuda.stream(stream):
                x.fill_((idx + 1) * (step + 1) / 16.0)
                w.neg_()
                graph.replay()
        for stream, graph, x, w, bias, out in states:
            stream.synchronize()
            torch.testing.assert_close(
                out, F.linear(x, w, bias), atol=2e-2, rtol=1.6e-2
            )


@torch.inference_mode()
def test_unquant_integration_apply_into_and_addend(monkeypatch):
    fake_exec = SimpleNamespace(
        kernel=SimpleNamespace(
            bf16_gemm_backend="auto", disable_flashinfer_autotune=True
        ),
        deterministic=SimpleNamespace(enable_deterministic_inference=False),
    )
    fake_platform = SimpleNamespace(
        is_sm90=False,
        is_sm100=False,
        is_sm120=False,
        device_sm=89,
    )
    monkeypatch.setattr(unquant, "get_exec", lambda: fake_exec)
    monkeypatch.setattr(unquant, "get_platform", lambda: fake_platform)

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
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            model_capture_mode,
        )

        unquant.initialize_bf16_gemm_config()
        assert unquant._sm89_bf16_splitk_gemm is sm89_bf16_splitk_gemm

        x, w, bias = _make_inputs(8, 24, 5120, seed=99, with_bias=True)
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(w, requires_grad=False)
        method = unquant.UnquantizedLinearMethod()
        addend = torch.randn((8, 24), device="cuda", dtype=torch.bfloat16)
        addend_before = addend.clone()

        calls = []

        def spy_sm89(*args, **kwargs):
            calls.append(True)
            return sm89_bf16_splitk_gemm(*args, **kwargs)

        # Eager mode bypasses SM89 Split-K and stays on cuBLASLt.
        with monkeypatch.context() as mp:
            mp.setattr(unquant, "_sm89_bf16_splitk_gemm", spy_sm89)
            assert torch.equal(method.apply(layer, x, bias), F.linear(x, w, bias))
            eager_out = torch.empty((8, 24), device="cuda", dtype=torch.bfloat16)
            method.apply_into(layer, x, eager_out)
            assert torch.equal(eager_out, F.linear(x, w))
            eager_add = addend_before.clone()
            y_eager_add = method.apply_with_addend(layer, x, eager_add)
            assert y_eager_add.data_ptr() == eager_add.data_ptr()
            assert calls == []

        with model_capture_mode():
            with monkeypatch.context() as mp:
                mp.setattr(unquant, "_sm89_bf16_splitk_gemm", spy_sm89)
                y_apply = method.apply(layer, x, bias)
                torch.testing.assert_close(
                    y_apply, F.linear(x, w, bias), atol=2e-2, rtol=1.6e-2
                )

                out_buf = torch.empty((8, 24), device="cuda", dtype=torch.bfloat16)
                y_into = method.apply_into(layer, x, out_buf, bias)
                assert y_into is out_buf
                torch.testing.assert_close(
                    y_into, F.linear(x, w, bias), atol=2e-2, rtol=1.6e-2
                )

                y_add = method.apply_with_addend(layer, x, addend)
                assert y_add.data_ptr() != addend.data_ptr()
                assert torch.equal(addend, addend_before)
                torch.testing.assert_close(
                    y_add, F.linear(x, w) + addend_before, atol=2e-2, rtol=1.6e-2
                )
                assert len(calls) == 3

            # Warmup + CUDA graph capture + replay through UnquantizedLinearMethod.apply.
            capture_stream = torch.cuda.Stream()
            capture_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture_stream):
                method.apply(layer, x, bias)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=capture_stream):
                    y_graph = method.apply(layer, x, bias)
            torch.cuda.current_stream().wait_stream(capture_stream)
            x_new, w_new, bias_new = _make_inputs(8, 24, 5120, seed=100, with_bias=True)
            x.copy_(x_new)
            layer.weight.copy_(w_new)
            bias.copy_(bias_new)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(
                y_graph, F.linear(x, layer.weight, bias), atol=2e-2, rtol=1.6e-2
            )

            # MoE routers bypass SM89 Split-K and fall back to cuBLAS even in capture mode.
            router = torch.nn.Module()
            router.weight = layer.weight
            router.is_moe_router = True
            calls.clear()

            with monkeypatch.context() as mp:
                mp.setattr(unquant, "_sm89_bf16_splitk_gemm", spy_sm89)
                assert torch.equal(
                    method.apply(router, x, bias), F.linear(x, layer.weight, bias)
                )
                router_out = torch.empty((8, 24), device="cuda", dtype=torch.bfloat16)
                method.apply_into(router, x, router_out)
                assert torch.equal(router_out, F.linear(x, layer.weight))
                router_add = addend_before.clone()
                y_router_add = method.apply_with_addend(router, x, router_add)
                assert y_router_add.data_ptr() == router_add.data_ptr()
                assert calls == []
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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
