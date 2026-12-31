"""Unit tests for Amazon Ergo SM90 Humming MXFP4 MoE and fused expert norm kernels."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@pytest.fixture(autouse=True)
def _runtime_context():
    from sglang.srt.runtime_context import get_context

    with get_context().override_server_args(model_path="dummy"):
        yield


def _skip_unless_sm90():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs SM90 CUDA")


def _make_humming_test_pair(
    E_global: int, E_local: int, K: int, N: int, *, build_marlin: bool = True
):
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        prepare_moe_mxfp4_layer_for_marlin,
    )
    from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod, quantize_to_mxfp4

    w13_fp = (torch.randn(E_local, N, K, device="cuda") * (K**-0.5)).bfloat16()
    w2_fp = (torch.randn(E_local, K, N, device="cuda") * (N**-0.5)).bfloat16()
    w13_q, w13_s = quantize_to_mxfp4(w13_fp)
    w2_q, w2_s = quantize_to_mxfp4(w2_fp)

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

    h_layer = torch.nn.Module()
    h_layer.num_experts = E_global
    h_layer.num_local_experts = E_local
    h_layer.hidden_size = K
    h_layer.intermediate_size_per_partition = N
    h_layer.params_dtype = torch.bfloat16
    h_layer.moe_runner_config = rc
    h_layer.dispatcher = disp
    h_layer.w13_weight = torch.nn.Parameter(w13_q.clone(), requires_grad=False)
    h_layer.w13_weight_scale = torch.nn.Parameter(w13_s.clone(), requires_grad=False)
    h_layer.w2_weight = torch.nn.Parameter(w2_q.clone(), requires_grad=False)
    h_layer.w2_weight_scale = torch.nn.Parameter(w2_s.clone(), requires_grad=False)

    method = Mxfp4MoEMethod(prefix="test_humming")
    method.with_bias = False
    method.use_hpc_ops = False
    method.use_deepgemm_mxfp4_w4a16_mma = False
    method.use_mega_moe = False
    method.use_marlin = True
    method.use_deepgemm_mxfp4_w4a16_valu = False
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


def _sample_routes(M: int, E_global: int, topk: int, expert_map: torch.Tensor):
    global_ids = torch.stack(
        [
            torch.randperm(E_global, dtype=torch.int32, device="cuda")[:topk]
            for _ in range(M)
        ]
    )
    local_ids = torch.where(global_ids >= 0, expert_map[global_ids], -1)
    weights = torch.softmax(torch.randn(M, topk, device="cuda"), dim=-1).float()
    return local_ids, weights


def test_ergo_sm90_triton_kernels():
    _skip_unless_sm90()
    from sglang.kernels.ops.moe.ep_moe_kernels import (
        expert_rmsnorm_weighted_sum,
        relu2_row_masked,
    )

    torch.manual_seed(1)
    M, topk, H, E_local, eps = 17, 8, 8192, 32, 1e-12
    eo = torch.randn(M, topk, H, dtype=torch.bfloat16, device="cuda")
    ids = torch.randint(-1, E_local, (M, topk), dtype=torch.int32, device="cuda")
    ids[ids < 0] = -1
    ids[:, ::2] = -1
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
            v = eo[act, s].float()
            rstd = torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + eps)
            ref[act] += (v * rstd * sc[ids[act, s].long()]).bfloat16().float() * rw[
                act, s : s + 1
            ]
    torch.testing.assert_close(out, ref.bfloat16(), rtol=1e-2, atol=1e-2)

    rows, cols = 64, 4096
    inp = torch.randn(rows, cols, dtype=torch.bfloat16, device="cuda")
    row_ids = torch.randint(-1, E_local, (rows,), dtype=torch.int32, device="cuda")
    row_ids[::3] = -1
    inp_poisoned = inp.clone()
    inp_poisoned[row_ids < 0] = float("nan")
    act = row_ids >= 0
    out_r = torch.full((rows, cols), 42.0, dtype=torch.bfloat16, device="cuda")
    relu2_row_masked(inp_poisoned, out_r, row_ids)
    torch.testing.assert_close(
        out_r[act], (torch.relu(inp[act].float()) ** 2).bfloat16()
    )
    assert torch.all(out_r[~act] == 42.0)


def test_humming_mxfp4_sm90_parity():
    _skip_unless_sm90()
    from sgl_kernel.scalar_type import scalar_types

    from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

    torch.manual_seed(21)
    ws = marlin_make_workspace(torch.device("cuda"), max_blocks_per_sm=4)
    configs = [(1024, 512, (1, 64), False)]
    if torch.cuda.get_device_properties(0).multi_processor_count >= 132:
        configs.append((8192, 4096, (1, 256, 257), True))

    for K, N, m_list, expect_tuned in configs:
        E_global, E_local, topk = 256, 32, 8
        method, h_layer, m_layer, expert_map = _make_humming_test_pair(
            E_global, E_local, K, N
        )
        assert h_layer._use_humming_mxfp4
        assert h_layer._humming_mxfp4_cfg["tuned_ergo_h200"] == expect_tuned

        for M in m_list:
            x = (
                torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
            ).contiguous()
            local_ids, weights = _sample_routes(M, E_global, topk, expert_map)
            disp_out = SimpleNamespace(
                hidden_states=x,
                topk_output=SimpleNamespace(topk_ids=local_ids, topk_weights=weights),
            )
            h_out = method._apply_marlin(h_layer, disp_out).hidden_states
            m_out = fused_marlin_moe(
                hidden_states=x,
                w1=m_layer.w13_weight,
                w2=m_layer.w2_weight,
                w1_scale=m_layer.w13_weight_scale,
                w2_scale=m_layer.w2_weight_scale,
                gating_output=torch.zeros(
                    M, E_global, dtype=torch.float32, device="cuda"
                ),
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
            active = local_ids >= 0
            if active.any():
                rel = (h_out[active] - m_out[active]).float().norm().item() / max(
                    1e-12, m_out[active].float().norm().item()
                )
                assert rel < 2e-3, f"(K={K}, N={N}, M={M}) rel={rel}"

    # Empty batch with both int32 and int64 ids.
    for ids_dtype in (torch.int32, torch.int64):
        disp_empty = SimpleNamespace(
            hidden_states=torch.empty((0, K), dtype=torch.bfloat16, device="cuda"),
            topk_output=SimpleNamespace(
                topk_ids=torch.empty((0, topk), dtype=ids_dtype, device="cuda"),
                topk_weights=torch.empty((0, topk), dtype=torch.float32, device="cuda"),
            ),
        )
        assert method._apply_marlin(h_layer, disp_empty).hidden_states.shape == (
            0,
            topk,
            K,
        )


def test_humming_mxfp4_sm90_cuda_graph():
    _skip_unless_sm90()
    from sglang.kernels.ops.moe.ep_moe_kernels import expert_rmsnorm_weighted_sum

    torch.manual_seed(29)
    K, N, E_global, E_local, topk, M = 1024, 512, 256, 32, 8, 64
    method, h_layer, _, expert_map = _make_humming_test_pair(
        E_global, E_local, K, N, build_marlin=False
    )

    x_buf = (torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5).contiguous()
    l_buf, w_buf = _sample_routes(M, E_global, topk, expert_map)
    disp_out = SimpleNamespace(
        hidden_states=x_buf,
        topk_output=SimpleNamespace(topk_ids=l_buf, topk_weights=w_buf),
    )

    _ = method._apply_marlin(h_layer, disp_out).hidden_states
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_cg = method._apply_marlin(h_layer, disp_out).hidden_states

    x_buf.copy_(torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5)
    l_new, _ = _sample_routes(M, E_global, topk, expert_map)
    l_buf.copy_(l_new)
    g.replay()
    out_eager = method._apply_marlin(h_layer, disp_out).hidden_states
    torch.testing.assert_close(out_cg[l_new >= 0], out_eager[l_new >= 0])

    # All-inactive (-1) routes produce zeros and keep locks clean.
    sc = torch.ones((E_local, K), dtype=torch.float32, device="cuda")
    l_buf.fill_(-1)
    h_layer._humming_moe.locks.zero_()
    g.replay()
    torch.cuda.synchronize()
    reduced = expert_rmsnorm_weighted_sum(out_cg, l_buf, w_buf, sc, 1e-12)
    assert reduced.abs().max().item() == 0.0
    assert h_layer._humming_moe.locks.abs().max().item() == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
