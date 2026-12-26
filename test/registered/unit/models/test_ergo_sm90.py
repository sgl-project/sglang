"""Unit tests for Amazon Ergo SM90 Humming MXFP4 MoE and fused expert norm kernels."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def test_ergo_fused_masked_expert_rmsnorm_weighted_sum_parity_and_nan_safety_cuda():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs SM90 CUDA")
    from sglang.kernels.ops.moe.ep_moe_kernels import expert_rmsnorm_weighted_sum

    torch.manual_seed(1)
    M, topk, H, E_local = 17, 8, 8192, 32
    eps = 1e-12
    eo = torch.randn(M, topk, H, dtype=torch.bfloat16, device="cuda")
    ids = torch.randint(-1, E_local, (M, topk), dtype=torch.int32, device="cuda")
    ids[ids < 0] = -1
    # Force some -1 inactive rows and poison them with NaN to verify they are never loaded.
    ids[:, ::2] = -1
    eo_clean = eo.clone()
    eo_clean[ids < 0] = 0.0
    eo_poisoned = eo.clone()
    eo_poisoned[ids < 0] = float("nan")
    rw = torch.softmax(torch.randn(M, topk, device="cuda"), dim=-1).float()
    sc = torch.randn(E_local, H, dtype=torch.float32, device="cuda")

    out = expert_rmsnorm_weighted_sum(eo_poisoned, ids, rw, sc, eps)
    assert not torch.isnan(out).any()

    ref = torch.zeros(M, H, dtype=torch.float32, device="cuda")
    for s in range(topk):
        act = (ids[:, s] >= 0) & (ids[:, s] < E_local)
        if act.any():
            v = eo_clean[act, s].float()
            rstd = torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + eps)
            normed = (v * rstd * sc[ids[act, s].long()]).bfloat16().float()
            ref[act] += normed * rw[act, s : s + 1]
    torch.testing.assert_close(out, ref.bfloat16(), rtol=1e-2, atol=1e-2)


def test_relu2_row_masked_parity_and_nan_safety_cuda():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from sglang.kernels.ops.moe.ep_moe_kernels import relu2_row_masked

    torch.manual_seed(3)
    rows, cols = 64, 4096
    inp = torch.randn(rows, cols, dtype=torch.bfloat16, device="cuda")
    row_ids = torch.randint(-1, 32, (rows,), dtype=torch.int32, device="cuda")
    row_ids[::3] = -1

    inp_poisoned = inp.clone()
    inp_poisoned[row_ids < 0] = float("nan")
    out = torch.full((rows, cols), 42.0, dtype=torch.bfloat16, device="cuda")

    relu2_row_masked(inp_poisoned, out, row_ids)
    active = row_ids >= 0
    expected = (torch.relu(inp[active].float()) ** 2).bfloat16()
    torch.testing.assert_close(out[active], expected)
    assert torch.all(out[~active] == 42.0)

    # Unmasked (row_ids=None) processes every row; empty [0, cols] is a no-op.
    out_all = torch.empty_like(inp)
    relu2_row_masked(inp, out_all)
    torch.testing.assert_close(out_all, (torch.relu(inp.float()) ** 2).bfloat16())

    empty = torch.empty((0, cols), dtype=torch.bfloat16, device="cuda")
    relu2_row_masked(empty, empty, torch.empty((0,), dtype=torch.int32, device="cuda"))


def test_mxfp4_marlin_drops_bias_placeholders_when_not_with_bias(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("needs SM90+ CUDA")

    from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod, quantize_to_mxfp4

    # Keep plain Marlin selected so the test isolates bias-placeholder handling.
    monkeypatch.setenv("SGLANG_MXFP4_SM90_HUMMING", "0")

    torch.manual_seed(17)
    E_local, K, N = 2, 512, 256

    def _make_raw_layer(with_nonzero_bias: bool):
        w13_fp = (torch.randn(E_local, N, K, device="cuda") * 0.05).bfloat16()
        w2_fp = (torch.randn(E_local, K, N, device="cuda") * 0.05).bfloat16()
        w13_q, w13_s = quantize_to_mxfp4(w13_fp)
        w2_q, w2_s = quantize_to_mxfp4(w2_fp)
        b13 = torch.zeros(E_local, N, dtype=torch.bfloat16, device="cuda")
        b2 = torch.zeros(E_local, K, dtype=torch.bfloat16, device="cuda")
        if with_nonzero_bias:
            b13[0, 0] = 0.25
            b2[1, 3] = -0.5
        return SimpleNamespace(
            num_local_experts=E_local,
            hidden_size=K,
            intermediate_size_per_partition=N,
            moe_runner_config=SimpleNamespace(
                is_gated=False,
                activation="relu2",
                no_combine=True,
                no_combine_keep_router_weight=False,
                gemm1_alpha=None,
                apply_router_weight_on_input=False,
            ),
            w13_weight=torch.nn.Parameter(w13_q, requires_grad=False),
            w13_weight_scale=torch.nn.Parameter(w13_s, requires_grad=False),
            w2_weight=torch.nn.Parameter(w2_q, requires_grad=False),
            w2_weight_scale=torch.nn.Parameter(w2_s, requires_grad=False),
            w13_weight_bias=torch.nn.Parameter(b13, requires_grad=False),
            w2_weight_bias=torch.nn.Parameter(b2, requires_grad=False),
        )

    def _make_method(*, with_bias: bool):
        m = object.__new__(Mxfp4MoEMethod)
        m.prefix = "test_mxfp4"
        m.with_bias = with_bias
        m.use_marlin = True
        m.use_mega_moe = False
        m.use_deepgemm_mxfp4_w4a16_valu = False
        m.use_deepgemm_mxfp4_w4a16_mma = False
        m.moe_runner_config = SimpleNamespace(
            is_gated=False,
            activation="relu2",
            no_combine=True,
            no_combine_keep_router_weight=False,
            gemm1_alpha=None,
            apply_router_weight_on_input=False,
        )
        return m

    # Simulate --load-format dummy filling random noise into bias placeholders when with_bias=False.
    dummy_layer = _make_raw_layer(with_nonzero_bias=True)
    _make_method(with_bias=False).process_weights_after_loading(dummy_layer)
    assert not hasattr(dummy_layer, "w13_weight_bias")
    assert not hasattr(dummy_layer, "w2_weight_bias")

    # When checkpoint actually ships biases (with_bias=True), drop zero biases and keep non-zero ones.
    zero_bias_layer = _make_raw_layer(with_nonzero_bias=False)
    _make_method(with_bias=True).process_weights_after_loading(zero_bias_layer)
    assert not hasattr(zero_bias_layer, "w13_weight_bias")
    assert not hasattr(zero_bias_layer, "w2_weight_bias")

    nonzero_bias_layer = _make_raw_layer(with_nonzero_bias=True)
    _make_method(with_bias=True).process_weights_after_loading(nonzero_bias_layer)
    assert getattr(nonzero_bias_layer, "w13_weight_bias", None) is not None
    assert getattr(nonzero_bias_layer, "w2_weight_bias", None) is not None


def _make_humming_test_pair(
    E_global: int, E_local: int, K: int, N: int, *, build_marlin: bool = True
):
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        prepare_moe_mxfp4_layer_for_marlin,
    )
    from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod, quantize_to_mxfp4

    w13_fp = (torch.randn(E_local, N, K, device="cuda") * (1.0 / (K**0.5))).bfloat16()
    w2_fp = (torch.randn(E_local, K, N, device="cuda") * (1.0 / (N**0.5))).bfloat16()
    w13_q, w13_s = quantize_to_mxfp4(w13_fp)
    w2_q, w2_s = quantize_to_mxfp4(w2_fp)
    del w13_fp, w2_fp

    expert_map = torch.full((E_global,), -1, dtype=torch.int32, device="cuda")
    expert_map[:E_local] = torch.arange(E_local, dtype=torch.int32, device="cuda")
    disp = SimpleNamespace(local_expert_mapping=expert_map, num_experts=E_global)
    rc = SimpleNamespace(
        is_gated=False,
        activation="relu2",
        no_combine=True,
        no_combine_keep_router_weight=False,
        gemm1_alpha=None,
        apply_router_weight_on_input=False,
        swiglu_limit=None,
        gemm1_clamp_limit=None,
    )

    class _MockFusedMoELayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = E_global
            self.num_local_experts = E_local
            self.hidden_size = K
            self.intermediate_size_per_partition = N
            self.params_dtype = torch.bfloat16
            self.moe_runner_config = rc
            self.dispatcher = disp
            self.w13_weight = torch.nn.Parameter(w13_q.clone(), requires_grad=False)
            self.w13_weight_scale = torch.nn.Parameter(
                w13_s.clone(), requires_grad=False
            )
            self.w2_weight = torch.nn.Parameter(w2_q.clone(), requires_grad=False)
            self.w2_weight_scale = torch.nn.Parameter(w2_s.clone(), requires_grad=False)

    h_layer = _MockFusedMoELayer()
    method = object.__new__(Mxfp4MoEMethod)
    method.prefix = "test_humming"
    method.with_bias = False
    method.use_marlin = True
    method.use_mega_moe = False
    method.use_deepgemm_mxfp4_w4a16_valu = False
    method.use_deepgemm_mxfp4_w4a16_mma = False
    method.use_deep_gemm = False
    method.use_aiter_moe = False
    method.use_flashinfer = False
    method._fi_kernel = None
    method.hidden_size = K
    method.hidden_pad = 0
    method.intermediate_size_per_partition = N
    method.moe_runner_config = rc
    method.process_weights_after_loading(h_layer)

    m_layer = None
    if build_marlin:
        m_layer = SimpleNamespace(
            num_local_experts=E_local,
            hidden_size=K,
            intermediate_size_per_partition=N,
            moe_runner_config=rc,
            w13_weight=torch.nn.Parameter(w13_q, requires_grad=False),
            w13_weight_scale=torch.nn.Parameter(w13_s, requires_grad=False),
            w2_weight=torch.nn.Parameter(w2_q, requires_grad=False),
            w2_weight_scale=torch.nn.Parameter(w2_s, requires_grad=False),
        )
        prepare_moe_mxfp4_layer_for_marlin(m_layer)
    return method, h_layer, m_layer, expert_map


def _marlin_ref_forward(m_layer, ws, x, global_ids, local_ids, weights, expert_map):
    from sgl_kernel.scalar_type import scalar_types

    from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe

    M, E_global = x.shape[0], expert_map.shape[0]
    return fused_marlin_moe(
        hidden_states=x,
        w1=m_layer.w13_weight,
        w2=m_layer.w2_weight,
        w1_scale=m_layer.w13_weight_scale,
        w2_scale=m_layer.w2_weight_scale,
        gating_output=torch.zeros(M, E_global, dtype=torch.float32, device="cuda"),
        topk_weights=weights,
        topk_ids=local_ids,
        global_num_experts=E_global,
        expert_map=expert_map,
        workspace=ws,
        num_bits=4,
        quant_type_id=scalar_types.float4_e2m1f.id,
        activation="relu2",
        is_gated=False,
        no_combine=True,
        no_combine_keep_router_weight=False,
    )


def test_humming_mxfp4_sm90_parity():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs SM90 CUDA")

    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

    torch.manual_seed(21)
    K, N, E_global, E_local, topk = 1024, 512, 256, 32, 8
    method, h_layer, m_layer, expert_map = _make_humming_test_pair(
        E_global, E_local, K, N
    )
    assert getattr(h_layer, "_use_humming_mxfp4", False)
    assert not h_layer._humming_mxfp4_cfg["tuned_ergo_h200"]

    ws = marlin_make_workspace(torch.device("cuda"), max_blocks_per_sm=4)
    for M in (1, 64, 512, 8192):
        x = (torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5).contiguous()
        global_ids = torch.stack(
            [
                torch.randperm(E_global, dtype=torch.int32, device="cuda")[:topk]
                for _ in range(M)
            ]
        )
        local_ids = torch.where(global_ids >= 0, expert_map[global_ids], -1)
        weights = torch.softmax(torch.randn(M, topk, device="cuda"), dim=-1).float()
        disp_out = SimpleNamespace(
            hidden_states=x,
            topk_output=SimpleNamespace(topk_ids=local_ids, topk_weights=weights),
        )
        h_out = method._apply_marlin(h_layer, disp_out).hidden_states
        m_out = _marlin_ref_forward(
            m_layer, ws, x, global_ids, local_ids, weights, expert_map
        )
        active = local_ids >= 0
        if active.any():
            rel = (h_out[active] - m_out[active]).float().norm().item() / max(
                1e-12, m_out[active].float().norm().item()
            )
            assert rel < 2e-3, f"M={M} humming rel={rel}"


def test_humming_mxfp4_sm90_tuned_ergo_h200_shape_parity():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs SM90 CUDA")
    if torch.cuda.get_device_properties(0).multi_processor_count < 132:
        pytest.skip("tuned Ergo table targets >=132-SM SM90 GPUs (H200)")

    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

    torch.manual_seed(27)
    K, N, E_global, E_local, topk = 8192, 4096, 256, 32, 8
    method, h_layer, m_layer, expert_map = _make_humming_test_pair(
        E_global, E_local, K, N
    )
    assert getattr(h_layer, "_use_humming_mxfp4", False)
    assert h_layer._humming_mxfp4_cfg["tuned_ergo_h200"]

    ws = marlin_make_workspace(torch.device("cuda"), max_blocks_per_sm=4)
    # Valid_shape_m = M * topk / ep_size == M here (topk=8, ep_size=8), covering both
    # the <=256 small-M bucket edge and the >256 WGMMA+TMA prefill bucket.
    for M in (1, 128, 256, 257):
        x = (torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5).contiguous()
        global_ids = torch.stack(
            [
                torch.randperm(E_global, dtype=torch.int32, device="cuda")[:topk]
                for _ in range(M)
            ]
        )
        local_ids = torch.where(global_ids >= 0, expert_map[global_ids], -1)
        weights = torch.softmax(torch.randn(M, topk, device="cuda"), dim=-1).float()
        disp_out = SimpleNamespace(
            hidden_states=x,
            topk_output=SimpleNamespace(topk_ids=local_ids, topk_weights=weights),
        )
        h_out = method._apply_marlin(h_layer, disp_out).hidden_states
        m_out = _marlin_ref_forward(
            m_layer, ws, x, global_ids, local_ids, weights, expert_map
        )
        active = local_ids >= 0
        if M >= 128:
            assert active.any()
        if active.any():
            rel = (h_out[active] - m_out[active]).float().norm().item() / max(
                1e-12, m_out[active].float().norm().item()
            )
            assert rel < 2e-3, f"Ergo shape M={M} humming rel={rel}"


def test_humming_mxfp4_sm90_all_inactive():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs SM90 CUDA")

    from sglang.kernels.ops.moe.ep_moe_kernels import expert_rmsnorm_weighted_sum

    torch.manual_seed(23)
    K, N, E_global, E_local, topk = 1024, 512, 256, 32, 8
    method, h_layer, _, _ = _make_humming_test_pair(
        E_global, E_local, K, N, build_marlin=False
    )
    sc = torch.ones((E_local, K), dtype=torch.float32, device="cuda")

    for M in (1, 64):
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        l_ids = torch.full((M, topk), -1, dtype=torch.int32, device="cuda")
        rw = torch.ones((M, topk), dtype=torch.float32, device="cuda")
        disp_out = SimpleNamespace(
            hidden_states=x,
            topk_output=SimpleNamespace(topk_ids=l_ids, topk_weights=rw),
        )
        h_layer._humming_moe.locks.zero_()
        out_eag = expert_rmsnorm_weighted_sum(
            method._apply_marlin(h_layer, disp_out).hidden_states, l_ids, rw, sc, 1e-12
        )
        assert out_eag.abs().max().item() == 0.0
        assert h_layer._humming_moe.locks.abs().max().item() == 0

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_cg = expert_rmsnorm_weighted_sum(
                method._apply_marlin(h_layer, disp_out).hidden_states,
                l_ids,
                rw,
                sc,
                1e-12,
            )
        g.replay()
        torch.cuda.synchronize()
        assert out_cg.abs().max().item() == 0.0
        assert h_layer._humming_moe.locks.abs().max().item() == 0


def test_humming_mxfp4_sm90_empty_batch():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs SM90 CUDA")

    from sglang.kernels.ops.moe.ep_moe_kernels import expert_rmsnorm_weighted_sum

    torch.manual_seed(25)
    K, N, E_global, E_local, topk = 1024, 512, 256, 32, 8
    method, h_layer, _, _ = _make_humming_test_pair(
        E_global, E_local, K, N, build_marlin=False
    )
    sc = torch.ones((E_local, K), dtype=torch.float32, device="cuda")

    for ids_dtype in (torch.int32, torch.int64):
        x = torch.empty((0, K), dtype=torch.bfloat16, device="cuda")
        l_ids = torch.empty((0, topk), dtype=ids_dtype, device="cuda")
        rw = torch.empty((0, topk), dtype=torch.float32, device="cuda")
        disp_out = SimpleNamespace(
            hidden_states=x,
            topk_output=SimpleNamespace(topk_ids=l_ids, topk_weights=rw),
        )
        out = method._apply_marlin(h_layer, disp_out).hidden_states
        assert out.shape == (0, topk, K)
        assert out.dtype == torch.bfloat16
        assert out.device == x.device

        reduced = expert_rmsnorm_weighted_sum(out, l_ids.to(torch.int32), rw, sc, 1e-12)
        assert reduced.shape == (0, K)
        assert reduced.dtype == torch.bfloat16


def test_humming_mxfp4_sm90_cuda_graph_replay():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs SM90 CUDA")

    torch.manual_seed(29)
    K, N, E_global, E_local, topk = 1024, 512, 256, 32, 8
    method, h_layer, _, expert_map = _make_humming_test_pair(
        E_global, E_local, K, N, build_marlin=False
    )

    for M in (64, 8192):
        x_buf = (
            torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        ).contiguous()
        global_ids = torch.stack(
            [
                torch.randperm(E_global, dtype=torch.int32, device="cuda")[:topk]
                for _ in range(M)
            ]
        )
        l_buf = torch.where(global_ids >= 0, expert_map[global_ids], -1)
        w_buf = torch.softmax(torch.randn(M, topk, device="cuda"), dim=-1).float()
        disp_out = SimpleNamespace(
            hidden_states=x_buf,
            topk_output=SimpleNamespace(topk_ids=l_buf, topk_weights=w_buf),
        )

        # Warmup and capture
        _ = method._apply_marlin(h_layer, disp_out).hidden_states
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_cg = method._apply_marlin(h_layer, disp_out).hidden_states

        # Mutate inputs in-place and verify replay matches eager
        x_new = (
            torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        ).contiguous()
        g_new = torch.stack(
            [
                torch.randperm(E_global, dtype=torch.int32, device="cuda")[:topk]
                for _ in range(M)
            ]
        )
        l_new = torch.where(g_new >= 0, expert_map[g_new], -1)
        x_buf.copy_(x_new)
        l_buf.copy_(l_new)
        g.replay()
        out_eager = method._apply_marlin(h_layer, disp_out).hidden_states
        active = l_new >= 0
        torch.testing.assert_close(out_cg[active], out_eager[active])


def test_humming_mxfp4_sm90_env_toggle(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs SM90 CUDA")

    monkeypatch.setenv("SGLANG_MXFP4_SM90_HUMMING", "0")
    torch.manual_seed(31)
    _, h_layer, _, _ = _make_humming_test_pair(16, 4, 512, 256, build_marlin=False)
    assert not getattr(h_layer, "_use_humming_mxfp4", False)
    assert getattr(h_layer, "_mxfp4_backend", None) != "humming_mxfp4"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
