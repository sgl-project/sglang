import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.layers.moe.fused_moe_triton.layer import (
    _nvfp4_hidden_size_is_aligned,
    _supports_routed_deferred_finalize,
)
from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm as fi_trtllm
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.modelopt_quant import ModelOptNvFp4FusedMoEMethod
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _StubBackend:
    def __init__(
        self,
        *,
        trtllm: bool = False,
        trtllm_routed: bool = False,
        lora: bool = False,
        marlin: bool = False,
    ):
        self._trtllm = trtllm
        self._trtllm_routed = trtllm_routed
        self._lora = lora
        self._marlin = marlin

    def is_flashinfer_trtllm(self) -> bool:
        return self._trtllm

    def is_flashinfer_trtllm_routed(self) -> bool:
        return self._trtllm_routed

    def is_lora(self) -> bool:
        return self._lora

    def is_marlin(self) -> bool:
        return self._marlin


def _make_nvfp4_qm(*, use_per_token_activation: bool = False):
    qm = Mock(spec=ModelOptNvFp4FusedMoEMethod)
    qm.quant_config = SimpleNamespace(
        use_per_token_activation=use_per_token_activation,
    )
    return qm


def test_nvfp4_trtllm_enables_routed_deferred_finalize():
    qm = _make_nvfp4_qm(use_per_token_activation=False)
    assert _supports_routed_deferred_finalize(
        quant_method=qm,
        runner_backend=_StubBackend(trtllm=True),
        deferred_finalize_enabled=True,
        fp8_block=False,
        a2a_is_none=True,
        hidden_size=6144,
        is_gated=True,
    )
    assert _supports_routed_deferred_finalize(
        quant_method=qm,
        runner_backend=_StubBackend(trtllm_routed=True),
        deferred_finalize_enabled=True,
        fp8_block=False,
        a2a_is_none=True,
        hidden_size=6144,
        is_gated=True,
    )
    assert not _supports_routed_deferred_finalize(
        quant_method=qm,
        runner_backend=_StubBackend(trtllm=True),
        deferred_finalize_enabled=False,
        fp8_block=False,
        a2a_is_none=True,
        hidden_size=6144,
        is_gated=True,
    )
    assert not _supports_routed_deferred_finalize(
        quant_method=qm,
        runner_backend=_StubBackend(trtllm=True),
        deferred_finalize_enabled=True,
        fp8_block=False,
        a2a_is_none=False,
        hidden_size=6144,
        is_gated=True,
    )
    assert not _supports_routed_deferred_finalize(
        quant_method=qm,
        runner_backend=_StubBackend(trtllm=True, lora=True),
        deferred_finalize_enabled=True,
        fp8_block=False,
        a2a_is_none=True,
        hidden_size=6144,
        is_gated=True,
    )
    assert not _supports_routed_deferred_finalize(
        quant_method=SimpleNamespace(),
        runner_backend=_StubBackend(trtllm=True),
        deferred_finalize_enabled=True,
        fp8_block=False,
        a2a_is_none=True,
        hidden_size=6144,
        is_gated=True,
    )


def test_nvfp4_hidden_padding_alignment_blocks_deferred_finalize():
    qm_static = _make_nvfp4_qm(use_per_token_activation=False)
    qm_dynamic = _make_nvfp4_qm(use_per_token_activation=True)

    # Normal alignment = 256 (gated static/dynamic and non-gated static).
    assert not _nvfp4_hidden_size_is_aligned(qm_static, hidden_size=2176, is_gated=True)
    assert _nvfp4_hidden_size_is_aligned(qm_static, hidden_size=2304, is_gated=True)
    assert not _nvfp4_hidden_size_is_aligned(
        qm_dynamic, hidden_size=2176, is_gated=True
    )
    assert _nvfp4_hidden_size_is_aligned(qm_dynamic, hidden_size=2304, is_gated=True)
    assert _nvfp4_hidden_size_is_aligned(qm_static, hidden_size=2304, is_gated=False)

    # Non-gated dynamic activation requires 512 alignment.
    assert not _nvfp4_hidden_size_is_aligned(
        qm_dynamic, hidden_size=2304, is_gated=False
    )
    assert _nvfp4_hidden_size_is_aligned(qm_dynamic, hidden_size=2560, is_gated=False)

    # Predicate stays consistent with the weight-padding rule.
    assert not _supports_routed_deferred_finalize(
        quant_method=qm_static,
        runner_backend=_StubBackend(trtllm=True),
        deferred_finalize_enabled=True,
        fp8_block=False,
        a2a_is_none=True,
        hidden_size=2176,
        is_gated=True,
    )
    assert not _supports_routed_deferred_finalize(
        quant_method=qm_dynamic,
        runner_backend=_StubBackend(trtllm_routed=True),
        deferred_finalize_enabled=True,
        fp8_block=False,
        a2a_is_none=True,
        hidden_size=2304,
        is_gated=False,
    )


@pytest.mark.parametrize(
    "hidden_size,padded_hidden_size,expect_deferred",
    [
        (256, None, True),
        (2176, 2304, False),
    ],
)
def test_nvfp4_routed_deferred_consumer_matches_runner(
    monkeypatch, hidden_size, padded_hidden_size, expect_deferred
):
    qm = _make_nvfp4_qm(use_per_token_activation=False)
    supports = _supports_routed_deferred_finalize(
        quant_method=qm,
        runner_backend=_StubBackend(trtllm=True),
        deferred_finalize_enabled=True,
        fp8_block=False,
        a2a_is_none=True,
        hidden_size=hidden_size,
        is_gated=True,
    )
    assert supports is expect_deferred

    seen_do_finalize = []

    def _fake_fp4_quantize(
        x, scale, sf_vec_size, is_swizzled, is_sf_8x4, *, enable_pdl=None
    ):
        m, h = x.shape
        return (
            torch.zeros((m, h // 2), dtype=torch.uint8),
            torch.zeros((m, h // 16), dtype=torch.uint8),
        )

    def _fake_routed_moe(**kwargs):
        seen_do_finalize.append(kwargs["do_finalize"])
        eff_h = kwargs["hidden_states"].shape[-1] * 2
        if kwargs["do_finalize"]:
            return [torch.ones((1, eff_h), dtype=torch.bfloat16)]
        gemm2 = torch.ones((1, 2, eff_h), dtype=torch.bfloat16)
        weights = torch.full((1, 2), 0.5, dtype=torch.bfloat16)
        perm = torch.tensor([[0, 1]], dtype=torch.int32)
        return (gemm2, weights, perm)

    fake_flashinfer = types.ModuleType("flashinfer")
    fake_flashinfer.fp4_quantize = _fake_fp4_quantize
    fake_fused_moe = types.ModuleType("flashinfer.fused_moe")
    fake_fused_moe.trtllm_fp4_block_scale_moe = _fake_routed_moe
    fake_fused_moe.trtllm_fp4_block_scale_routed_moe = _fake_routed_moe
    monkeypatch.setitem(sys.modules, "flashinfer", fake_flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe", fake_fused_moe)
    monkeypatch.setattr(fi_trtllm, "fp4_quantize", _fake_fp4_quantize)
    monkeypatch.setattr(fi_trtllm, "get_activation_type", lambda *a, **kw: 0)
    monkeypatch.setattr(
        fi_trtllm,
        "_get_fp4_moe_output_buffer",
        lambda num_tokens, hidden_size, dtype, device, symmetric=True, provided=None: (
            torch.empty((num_tokens, hidden_size), dtype=dtype, device=device)
        ),
    )
    monkeypatch.setattr(
        fi_trtllm,
        "_get_routing_for_flashinfer_routed",
        lambda topk_output: torch.zeros((1, 2), dtype=torch.int32),
    )
    monkeypatch.setattr(fi_trtllm, "_routing_top_k", lambda routing: 2)
    monkeypatch.setattr(fi_trtllm, "trtllm_moe_enable_pdl", lambda n: False)

    x = torch.zeros((1, hidden_size), dtype=torch.bfloat16)
    topk = StandardTopKOutput(
        topk_weights=torch.full((1, 2), 0.5, dtype=torch.float32),
        topk_ids=torch.tensor([[0, 1]], dtype=torch.int32),
        router_logits=torch.zeros((1, 4), dtype=torch.bfloat16),
    )
    dispatch_output = StandardDispatchOutput(
        hidden_states=x,
        hidden_states_scale=None,
        topk_output=topk,
    )
    quant_info = fi_trtllm.FlashInferTrtllmFp4MoeQuantInfo(
        w13_weight=torch.empty(1),
        w2_weight=torch.empty(1),
        w13_weight_scale=torch.empty(1, dtype=torch.uint8),
        w2_weight_scale=torch.empty(1, dtype=torch.uint8),
        g1_scale_c=torch.empty(1),
        g1_alphas=torch.empty(1),
        g2_alphas=torch.empty(1),
        w13_input_scale_quant=torch.ones(1, dtype=torch.float32),
        global_num_experts=4,
        local_expert_offset=0,
        local_num_experts=4,
        intermediate_size_per_partition=256,
        routing_method_type=1,
        use_per_token_activation=False,
        padded_hidden_size=padded_hidden_size,
    )
    runner_config = MoeRunnerConfig(
        num_experts=4,
        num_local_experts=4,
        hidden_size=hidden_size,
        intermediate_size_per_partition=256,
        layer_id=0,
        top_k=2,
        num_fused_shared_experts=0,
        params_dtype=torch.bfloat16,
        activation="silu",
        is_gated=True,
    )

    token = fi_trtllm._deferred_finalize_enabled.set(supports)
    try:
        out = fi_trtllm.fused_experts_none_to_flashinfer_trtllm_fp4(
            dispatch_output, quant_info, runner_config, use_routed_topk=False
        )
    finally:
        fi_trtllm._deferred_finalize_enabled.reset(token)

    assert seen_do_finalize == [not expect_deferred]
    if expect_deferred:
        assert isinstance(
            out.hidden_states, fi_trtllm.FlashInferTrtllmDeferredFinalizeOutput
        )
        assert out.hidden_states.gemm2_out.shape == (1, 2, hidden_size)
    else:
        assert isinstance(out.hidden_states, torch.Tensor)
        assert out.hidden_states.shape == (1, hidden_size)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
