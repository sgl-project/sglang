"""The Marlin MoE runner must apply an alpha-free gemm1_clamp_limit after SiLU."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
    fused_marlin_moe,
    silu_clamp_mul_func,
)
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.marlin import fused_experts_none_to_marlin
from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeRunnerBackend, initialize_moe_config
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    prepare_moe_mxfp4_layer_for_marlin,
)
from sglang.srt.layers.quantization.mxfp4_marlin_moe import (
    Mxfp4MarlinMoEMethod,
    build_marlin_moe_quant_info,
)
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.srt.utils.device import (
    is_sm90_supported,
    is_sm120_supported,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

EXPERTS, HIDDEN, INTERMEDIATE, TOPK, TOKENS = 4, 256, 128, 2, 8
CLAMP_LIMIT = 0.5
_REQUIRES_MARLIN = pytest.mark.skipif(
    not (is_sm90_supported() or is_sm120_supported()),
    reason="MXFP4 Marlin requires SM90 or SM120",
)


@contextmanager
def _moe_context():
    with get_context().override_server_args(
        model_path="dummy",
        device="cuda",
        moe_runner_backend="triton",
        ep_dispatch_algorithm=None,
        enable_eplb=False,
        enable_waterfill=False,
    ):
        moe_flags = get_flags().moe
        scoped_flags = {
            name: getattr(moe_flags, name) for name in moe_flags.__struct_fields__
        }
        with (
            moe_flags.override(**scoped_flags),
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                moe_ep_size=1,
                moe_ep_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_dp_size=1,
                attn_cp_size=1,
                tp_group=None,
            ),
        ):
            initialize_moe_config()
            yield


def _dequant_mxfp4(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    e2m1 = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        + [-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=packed.device,
    )
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    scale = torch.exp2(scales.float() - 127.0).repeat_interleave(32, dim=-1)
    return e2m1[codes.long()] * scale


def _make_layer(seed: int):
    torch.manual_seed(seed)
    method = Mxfp4MarlinMoEMethod(None, "test")
    layer = torch.nn.Module()
    layer.hidden_size = HIDDEN
    with torch.device("cuda"):
        method.create_weights(layer, EXPERTS, HIDDEN, INTERMEDIATE, torch.bfloat16)
    raw13 = torch.randint(
        0,
        256,
        (EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    raw2 = torch.randint(
        0, 256, (EXPERTS, HIDDEN, INTERMEDIATE // 2), dtype=torch.uint8, device="cuda"
    )
    sc13 = torch.randint(
        118,
        125,
        (EXPERTS, 2 * INTERMEDIATE, HIDDEN // 32),
        dtype=torch.uint8,
        device="cuda",
    )
    sc2 = torch.randint(
        118,
        125,
        (EXPERTS, HIDDEN, INTERMEDIATE // 32),
        dtype=torch.uint8,
        device="cuda",
    )
    layer.w13_weight.data.copy_(raw13.view(torch.int8))
    layer.w2_weight.data.copy_(raw2.view(torch.int8))
    layer.w13_weight_scale_inv.data.copy_(sc13.view(torch.float8_e8m0fnu))
    layer.w2_weight_scale_inv.data.copy_(sc2.view(torch.float8_e8m0fnu))
    layer.moe_runner_config = MoeRunnerConfig(is_gated=True)
    layer.dispatcher = SimpleNamespace(local_expert_mapping=None, num_experts=EXPERTS)
    w13_ref = _dequant_mxfp4(raw13, sc13)
    w2_ref = _dequant_mxfp4(raw2, sc2)
    prepare_moe_mxfp4_layer_for_marlin(layer)
    return layer, w13_ref, w2_ref


def _inputs(seed: int):
    torch.manual_seed(seed)
    x = torch.randn(TOKENS, HIDDEN, dtype=torch.bfloat16, device="cuda")
    logits = torch.randn(TOKENS, EXPERTS, dtype=torch.float32, device="cuda")
    probs = torch.softmax(logits, dim=-1)
    topk_weights, topk_ids = torch.topk(probs, TOPK, dim=-1)
    topk_weights = (topk_weights / topk_weights.sum(-1, keepdim=True)).float()
    topk_ids = topk_ids.to(torch.int32).contiguous()
    dispatch = StandardDispatchOutput(
        x, None, StandardTopKOutput(topk_weights, topk_ids, logits)
    )
    return dispatch


def _reference(x, w13_ref, w2_ref, topk_weights, topk_ids, *, after_silu: bool):
    out = torch.zeros(x.shape[0], HIDDEN, dtype=torch.float32, device=x.device)
    clamp_peak = -float("inf")
    for t in range(x.shape[0]):
        for r in range(topk_ids.shape[1]):
            expert = int(topk_ids[t, r])
            h = x[t].float() @ w13_ref[expert].T
            gate, up = h.chunk(2)
            up = up.clamp(min=-CLAMP_LIMIT, max=CLAMP_LIMIT)
            if after_silu:
                clamp_peak = max(clamp_peak, F.silu(gate).max().item())
                gate = F.silu(gate).clamp(max=CLAMP_LIMIT)
            else:
                clamp_peak = max(clamp_peak, gate.max().item())
                gate = F.silu(gate.clamp(max=CLAMP_LIMIT))
            out[t] += topk_weights[t, r].float() * ((gate * up) @ w2_ref[expert].T)
    return out, clamp_peak


def _oai_reference(x, w13_ref, w2_ref, topk_weights, topk_ids, alpha):
    out = torch.zeros(x.shape[0], HIDDEN, dtype=torch.float32, device=x.device)
    clamp_peak = -float("inf")
    for t in range(x.shape[0]):
        for r in range(topk_ids.shape[1]):
            expert = int(topk_ids[t, r])
            h = x[t].float() @ w13_ref[expert].T
            gate, up = h.chunk(2)
            clamp_peak = max(clamp_peak, gate.max().item())
            gate = gate.clamp(max=CLAMP_LIMIT)
            up = up.clamp(min=-CLAMP_LIMIT, max=CLAMP_LIMIT)
            act = gate * torch.sigmoid(alpha * gate) * (up + 1.0)
            out[t] += topk_weights[t, r].float() * (act @ w2_ref[expert].T)
    return out, clamp_peak


def test_silu_clamp_mul_func_writes_clamped_product_in_place():
    for inference in (False, True):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for rows in (8, 64, 2048, 16384):
                torch.manual_seed(rows)
                x = (torch.randn(rows, 2 * INTERMEDIATE, dtype=dtype) * 8).contiguous()
                x[:, :INTERMEDIATE].clamp_(min=-10.0, max=10.0)
                with torch.inference_mode(inference):
                    out = torch.empty(rows, INTERMEDIATE, dtype=dtype)
                    ptr = out.data_ptr()
                    silu_clamp_mul_func(out, x, CLAMP_LIMIT)
                    gate = F.silu(x[:, :INTERMEDIATE]).clamp(max=CLAMP_LIMIT)
                    up = x[:, INTERMEDIATE:].clamp(min=-CLAMP_LIMIT, max=CLAMP_LIMIT)
                    ref = torch.empty_like(out)
                    ref.copy_(gate * up)
                    assert out.data_ptr() == ptr
                    assert out.dtype == dtype and out.shape == (rows, INTERMEDIATE)
                    assert torch.equal(out, ref)
                    pre = F.silu(x[:, :INTERMEDIATE].clamp(max=CLAMP_LIMIT)) * up
                    assert not torch.equal(out, pre)


@_REQUIRES_MARLIN
def test_marlin_moe_alpha_free_clamp_limit_matches_triton():
    with _moe_context():
        layer, w13_ref, w2_ref = _make_layer(seed=11)
        dispatch = _inputs(seed=12)
        topk_output = dispatch.topk_output
        runner_config = MoeRunnerConfig(
            num_experts=EXPERTS,
            num_local_experts=EXPERTS,
            hidden_size=HIDDEN,
            intermediate_size_per_partition=INTERMEDIATE,
            top_k=TOPK,
            params_dtype=torch.bfloat16,
            activation="silu",
            is_gated=True,
            gemm1_clamp_limit=CLAMP_LIMIT,
            inplace=False,
        )
        expected, clamp_peak = _reference(
            dispatch.hidden_states,
            w13_ref,
            w2_ref,
            topk_output.topk_weights,
            topk_output.topk_ids,
            after_silu=True,
        )
        assert clamp_peak > CLAMP_LIMIT, (
            f"clamp is vacuous: peak {clamp_peak:.3f} <= {CLAMP_LIMIT}"
        )
        quant_info = build_marlin_moe_quant_info(layer)
        marlin_out = fused_experts_none_to_marlin(
            dispatch, quant_info, runner_config
        ).hidden_states

        triton_info = TritonMoeQuantInfo(
            w13_weight=w13_ref.to(torch.bfloat16).contiguous(),
            w2_weight=w2_ref.to(torch.bfloat16).contiguous(),
        )
        triton_out = (
            MoeRunner(MoeRunnerBackend.TRITON, runner_config)
            .run(dispatch, triton_info)
            .hidden_states
        )

        torch.testing.assert_close(triton_out.float(), expected, rtol=0.05, atol=0.05)
        torch.testing.assert_close(
            marlin_out.float(), triton_out.float(), rtol=0.05, atol=0.05
        )
        torch.testing.assert_close(marlin_out.float(), expected, rtol=0.05, atol=0.05)


@_REQUIRES_MARLIN
def test_marlin_moe_swiglu_limit_stays_pre_silu():
    with _moe_context():
        layer, w13_ref, w2_ref = _make_layer(seed=11)
        dispatch = _inputs(seed=12)
        topk_output = dispatch.topk_output
        expected, clamp_peak = _reference(
            dispatch.hidden_states,
            w13_ref,
            w2_ref,
            topk_output.topk_weights,
            topk_output.topk_ids,
            after_silu=False,
        )
        assert clamp_peak > CLAMP_LIMIT, (
            f"clamp is vacuous: peak {clamp_peak:.3f} <= {CLAMP_LIMIT}"
        )
        out = fused_marlin_moe(
            dispatch.hidden_states,
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            topk_output.router_logits,
            topk_output.topk_weights,
            topk_output.topk_ids,
            num_bits=4,
            clamp_limit=CLAMP_LIMIT,
        )
        torch.testing.assert_close(out.float(), expected, rtol=0.05, atol=0.05)


@_REQUIRES_MARLIN
def test_marlin_runner_clamp_mapping():
    with _moe_context():
        layer, w13_ref, w2_ref = _make_layer(seed=11)
        dispatch = _inputs(seed=12)
        topk_output = dispatch.topk_output
        quant_info = build_marlin_moe_quant_info(layer)
        triton_info = TritonMoeQuantInfo(
            w13_weight=w13_ref.to(torch.bfloat16).contiguous(),
            w2_weight=w2_ref.to(torch.bfloat16).contiguous(),
        )
        base_cfg = dict(
            num_experts=EXPERTS,
            num_local_experts=EXPERTS,
            hidden_size=HIDDEN,
            intermediate_size_per_partition=INTERMEDIATE,
            top_k=TOPK,
            params_dtype=torch.bfloat16,
            activation="silu",
            is_gated=True,
            inplace=False,
        )
        swiglu_cfg = MoeRunnerConfig(**base_cfg, swiglu_limit=CLAMP_LIMIT)
        expected, clamp_peak = _reference(
            dispatch.hidden_states,
            w13_ref,
            w2_ref,
            topk_output.topk_weights,
            topk_output.topk_ids,
            after_silu=False,
        )
        assert clamp_peak > CLAMP_LIMIT, (
            f"clamp is vacuous: peak {clamp_peak:.3f} <= {CLAMP_LIMIT}"
        )
        out = fused_experts_none_to_marlin(
            dispatch, quant_info, swiglu_cfg
        ).hidden_states
        torch.testing.assert_close(out.float(), expected, rtol=0.05, atol=0.05)

        both_cfg = MoeRunnerConfig(
            **base_cfg, swiglu_limit=CLAMP_LIMIT, gemm1_clamp_limit=CLAMP_LIMIT
        )
        out_both = fused_experts_none_to_marlin(
            dispatch, quant_info, both_cfg
        ).hidden_states
        torch.testing.assert_close(out_both.float(), expected, rtol=0.05, atol=0.05)

        alpha = 1.702
        oai_cfg = MoeRunnerConfig(
            **base_cfg,
            gemm1_alpha=alpha,
            gemm1_clamp_limit=CLAMP_LIMIT,
            gate_up_interleaved=False,
        )
        oai_ref, clamp_peak = _oai_reference(
            dispatch.hidden_states,
            w13_ref,
            w2_ref,
            topk_output.topk_weights,
            topk_output.topk_ids,
            alpha,
        )
        assert clamp_peak > CLAMP_LIMIT, (
            f"clamp is vacuous: peak {clamp_peak:.3f} <= {CLAMP_LIMIT}"
        )
        marlin_oai = fused_experts_none_to_marlin(
            dispatch, quant_info, oai_cfg
        ).hidden_states
        triton_oai = (
            MoeRunner(MoeRunnerBackend.TRITON, oai_cfg)
            .run(dispatch, triton_info)
            .hidden_states
        )
        torch.testing.assert_close(triton_oai.float(), oai_ref, rtol=0.05, atol=0.05)
        torch.testing.assert_close(
            marlin_oai.float(), triton_oai.float(), rtol=0.05, atol=0.05
        )
        torch.testing.assert_close(marlin_oai.float(), oai_ref, rtol=0.05, atol=0.05)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
