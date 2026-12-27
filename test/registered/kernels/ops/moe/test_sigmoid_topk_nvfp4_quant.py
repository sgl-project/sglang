"""Bit-exact parity tests for fused sigmoid top-k + linear NVFP4 quant (SM100+)."""

from __future__ import annotations

import sys
from unittest.mock import Mock

import pytest
import torch

from sglang.kernels.ops.moe import sigmoid_topk_nvfp4_quant
from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_requires_sm100 = pytest.mark.skipif(
    torch.version.cuda is None
    or getattr(torch.version, "hip", None) is not None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 10,
    reason="sigmoid_topk_nvfp4_quant requires CUDA SM100+",
)


@_requires_sm100
@pytest.mark.parametrize("m", [1, 4, 8, 16, 64, 128])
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
    # Include an all-zero block to verify zero-scale handling.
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
    ref_q = ref_q_bytes.reshape(m, h // 2)
    ref_s = ref_s_bytes.view(torch.uint8).reshape(m, h // 16)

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

    assert torch.equal(got_i, ref_i)
    assert torch.equal(got_w, ref_w)
    assert torch.equal(got_s.view(torch.uint8), ref_s)
    assert torch.equal(got_q, ref_q)


def test_nvfp4_handoff_isolates_scale_and_fp8_consumers():
    from sglang.srt.layers.moe import route_quant_handoff

    x = torch.empty((4, 6144), dtype=torch.bfloat16)
    gs1 = torch.tensor([1.5], dtype=torch.float32)
    gs2 = torch.tensor([2.5], dtype=torch.float32)
    q = torch.empty((4, 3072), dtype=torch.uint8)
    s = torch.empty((4, 384), dtype=torch.float8_e4m3fn)

    try:
        route_quant_handoff.stage(x, nvfp4_global_scale=gs1)
        # FP8 consumer must never consume an NVFP4-staged request.
        assert (
            route_quant_handoff.try_sigmoid_topk_fp8_quant(
                torch.zeros((4, 256)),
                torch.zeros((256,)),
                8,
                num_fused_shared_experts=0,
                renormalize=True,
                routed_scaling_factor=1.0,
                apply_routed_scaling_factor_on_output=True,
            )
            is None
        )
        route_quant_handoff._publish(
            x,
            torch.zeros((4, 8)),
            torch.zeros((4, 8), dtype=torch.int32),
            None,
            q,
            s,
            nvfp4_global_scale=gs1,
        )
        # Unscoped (FP8) take and mismatched scale take must miss without clearing.
        assert route_quant_handoff.take(x) is None
        assert route_quant_handoff.take(x, nvfp4_global_scale=gs2) is None
        # Matching scale take consumes once.
        hit = route_quant_handoff.take(x, nvfp4_global_scale=gs1)
        assert hit is not None and hit[1] is q and hit[2] is s
        assert route_quant_handoff.take(x, nvfp4_global_scale=gs1) is None
    finally:
        route_quant_handoff.clear()


def test_nvfp4_covered_scale_block_overflow_boundaries(monkeypatch):
    from sglang.kernels.jit.utils.arch import CompileArch

    class _FakeCudaMeta:
        def __init__(self, shape, dtype, strides, data_ptr=0):
            self.shape = shape
            self.dtype = dtype
            self._strides = strides
            self._data_ptr = data_ptr
            self.is_cuda = True
            self.device = torch.device("cuda:0")
            self.ndim = len(shape)

        def stride(self, dim):
            return self._strides[dim]

        def data_ptr(self):
            return self._data_ptr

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
        sigmoid_topk_nvfp4_quant,
        "is_cuda_sm_at_least",
        lambda major, device=None: True,
    )
    monkeypatch.setattr(
        sigmoid_topk_nvfp4_quant,
        "resolve_compile_arch",
        lambda policy, name="": CompileArch(10, 3, "a"),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda device=None: (10, 3),
    )

    bias = _FakeCudaMeta((256,), torch.float32, (1,))
    gs = _FakeCudaMeta((1,), torch.float32, (1,))

    def _check(m: int, h: int) -> bool:
        scores = _FakeCudaMeta((m, 256), torch.bfloat16, (256, 1))
        x = _FakeCudaMeta((m, h), torch.bfloat16, (h, 1))
        return sigmoid_topk_nvfp4_quant.covered(scores, bias, 8, x, gs)

    # Ordinary shape M=256, H=6144 (98,304 blocks).
    assert _check(256, 6144)
    # Exact boundary: M * (H / 16) == UINT32_MAX - 255 == 4,294,967,040.
    assert _check(256, 268435440)
    # M * (H / 16) == UINT32_MAX == 4,294,967,295 (div_ceil wraps uint32_t).
    assert not _check(255, 269488144)
    # M * (H / 16) == 2**32 (truncates to 0 in uint32_t).
    assert not _check(256, 268435456)
    # H > UINT32_MAX (breaks uint32_t elem_base).
    assert not _check(1, 1 << 32)

    with pytest.raises(ValueError, match="out of range"):
        sigmoid_topk_nvfp4_quant.sigmoid_topk_nvfp4_quant(
            _FakeCudaMeta((256, 256), torch.bfloat16, (256, 1)),
            bias,
            _FakeCudaMeta((256, 268435456), torch.bfloat16, (268435456, 1)),
            gs,
        )


def test_nvfp4_compile_target_device_switch_and_sm90_non_poison(monkeypatch):
    from sglang.kernels.jit.utils.arch import CompileArch

    caps = {
        torch.device("cuda:0"): (10, 0),
        torch.device("cuda:1"): (10, 3),
        torch.device("cuda:2"): (9, 0),
    }

    def _cap(device=None):
        if device is None:
            return (10, 0)
        return caps[torch.device(device)]

    monkeypatch.setattr(torch.cuda, "get_device_capability", _cap)
    monkeypatch.setattr(
        sigmoid_topk_nvfp4_quant,
        "is_cuda_sm_at_least",
        lambda major, device=None: _cap(device)[0] >= major,
    )
    load_calls = []
    monkeypatch.setattr(
        sigmoid_topk_nvfp4_quant,
        "_jit_load_ok",
        lambda: load_calls.append(1) or True,
    )

    # Prior SM90 lookup must miss without poisoning subsequent SM100 availability.
    monkeypatch.setattr(
        sigmoid_topk_nvfp4_quant,
        "resolve_compile_arch",
        lambda policy, name="": CompileArch(10, 0, "a"),
    )
    assert not sigmoid_topk_nvfp4_quant.available(torch.device("cuda:2"))
    assert load_calls == []
    assert sigmoid_topk_nvfp4_quant.available(torch.device("cuda:0"))
    assert len(load_calls) == 1
    # SM100-compiled specific target must reject SM103 device.
    assert not sigmoid_topk_nvfp4_quant.available(torch.device("cuda:1"))

    # Reverse order: SM103-compiled specific target must reject SM100 device.
    monkeypatch.setattr(
        sigmoid_topk_nvfp4_quant,
        "resolve_compile_arch",
        lambda policy, name="": CompileArch(10, 3, "a"),
    )
    assert sigmoid_topk_nvfp4_quant.available(torch.device("cuda:1"))
    assert not sigmoid_topk_nvfp4_quant.available(torch.device("cuda:0"))


def test_nvfp4_staging_rejects_dynamic_activation_and_padded_hidden(monkeypatch):
    from types import SimpleNamespace

    from sglang.srt.layers.quantization.modelopt_quant import (
        ModelOptNvFp4FusedMoEMethod,
    )
    from sglang.srt.models import deepseek_v2

    class _StubBackend:
        def is_flashinfer_trtllm(self):
            return True

        def is_flashinfer_trtllm_routed(self):
            return False

    class _StubA2A:
        def is_none(self):
            return True

    monkeypatch.setattr(deepseek_v2, "_is_cuda", True)
    monkeypatch.setattr(deepseek_v2, "get_moe_runner_backend", lambda: _StubBackend())
    monkeypatch.setattr(deepseek_v2, "get_moe_a2a_backend", lambda: _StubA2A())

    def _stages_nvfp4(*, dynamic: bool, hidden_size: int, padded_hidden_size):
        qm = Mock(spec=ModelOptNvFp4FusedMoEMethod)
        qm.quant_config = SimpleNamespace(use_per_token_activation=dynamic)
        moe = SimpleNamespace()
        moe.topk = SimpleNamespace(
            topk_config=SimpleNamespace(aot_gate_numerics=True),
        )
        moe.experts = SimpleNamespace(
            quant_method=qm,
            w13_input_scale_quant=torch.ones(1, dtype=torch.float32),
            trtllm_padded_hidden_size=padded_hidden_size,
            hidden_size=hidden_size,
            moe_runner_config=SimpleNamespace(is_gated=True),
        )
        return deepseek_v2.DeepseekV2MoE._stages_route_quant_nvfp4.__get__(moe)

    assert _stages_nvfp4(dynamic=False, hidden_size=6144, padded_hidden_size=None)
    assert not _stages_nvfp4(dynamic=True, hidden_size=6144, padded_hidden_size=None)
    assert not _stages_nvfp4(dynamic=False, hidden_size=2176, padded_hidden_size=2304)
    assert not _stages_nvfp4(dynamic=False, hidden_size=2176, padded_hidden_size=None)


@pytest.mark.parametrize("fail_at", ["topk_before_pub", "topk_after_pub", "experts"])
def test_nvfp4_handoff_cleared_on_exception(monkeypatch, fail_at):
    from types import SimpleNamespace

    from sglang.srt.layers.moe import route_quant_handoff
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.models import deepseek_v2

    x = torch.zeros((4, 6144), dtype=torch.bfloat16)
    gs = torch.tensor([1.5], dtype=torch.float32)
    q = torch.empty((4, 3072), dtype=torch.uint8)
    s = torch.empty((4, 384), dtype=torch.float8_e4m3fn)

    class _Boom(RuntimeError):
        pass

    def _topk(hs, logits, **kwargs):
        if fail_at == "topk_before_pub":
            raise _Boom("before publish")
        route_quant_handoff._publish(
            hs,
            torch.zeros((4, 8)),
            torch.zeros((4, 8), dtype=torch.int32),
            None,
            q,
            s,
            nvfp4_global_scale=gs,
        )
        if fail_at == "topk_after_pub":
            raise _Boom("after publish")
        return StandardTopKOutput(
            topk_weights=torch.zeros((4, 8), dtype=torch.float32),
            topk_ids=torch.zeros((4, 8), dtype=torch.int32),
            router_logits=logits,
        )

    def _experts(hs, topk_output, **kwargs):
        raise _Boom("runner failure")

    class _MoE(deepseek_v2.DeepseekV2MoE):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.topk = _topk
            self.experts = _experts

    moe = _MoE()
    moe.gate = lambda hs, alloc=None: torch.zeros((4, 256), dtype=torch.bfloat16)
    moe.experts.w13_input_scale_quant = gs
    moe.experts.supports_deferred_finalize = False
    moe.experts.supports_routed_deferred_finalize = False
    moe.experts.quant_method = SimpleNamespace()
    moe.shared_experts = None
    moe.num_fused_shared_experts = 0
    moe._shared_expert_tp1 = False
    moe._supports_fused_shared_mxfp8_decode = False
    moe._supports_fused_fp8_block_decode_router = False
    moe._supports_packed_fp8_block_decode_gate = False
    moe._stages_route_quant = False
    moe._stages_route_quant_nvfp4 = True
    moe.alt_stream = SimpleNamespace(wait_stream=lambda s: None)
    moe.routed_quant_stream = None
    moe._should_quant_routed_input_mxfp8 = lambda *a, **kw: False
    moe._should_quant_routed_input_nvfp4 = lambda *a, **kw: False
    moe.routed_scaling_factor = 1.0
    moe.routed_scaling_factor_fused_in_topk = True
    moe._maybe_quant_moe_input_once = lambda hs: None
    moe._effective_deferred_finalize_max_tokens = lambda: 0

    from contextlib import nullcontext

    monkeypatch.setattr(deepseek_v2, "_is_hip", False)
    monkeypatch.setattr(deepseek_v2, "_is_cuda", True)
    monkeypatch.setattr(deepseek_v2, "_is_musa", False)
    monkeypatch.setattr(deepseek_v2, "_use_aiter", False)
    monkeypatch.setattr(
        deepseek_v2,
        "get_forward",
        lambda: SimpleNamespace(flashinfer_trtllm_bypass=False),
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())

    try:
        with pytest.raises(_Boom):
            moe.forward_normal_dual_stream(x)
        assert route_quant_handoff._handoff.request_x is None
        assert route_quant_handoff._handoff.request_nvfp4_global_scale is None
        assert route_quant_handoff._handoff.produced_x is None
        assert route_quant_handoff._handoff.produced_nvfp4_global_scale is None
        assert route_quant_handoff.take(x, nvfp4_global_scale=gs) is None
    finally:
        route_quant_handoff.clear()


def test_nvfp4_scalar_global_scale_reshaped_for_jit_and_taken_by_original(monkeypatch):
    from types import SimpleNamespace

    from sglang.srt.layers.moe import route_quant_handoff

    scores = torch.zeros((4, 256), dtype=torch.bfloat16)
    bias = torch.zeros((256,), dtype=torch.float32)
    x = torch.zeros((4, 6144), dtype=torch.bfloat16)
    # ModelOpt supplies a 0-D scalar FP32 w13_input_scale_quant parameter.
    scalar_gs = torch.tensor(1.75, dtype=torch.float32)
    assert scalar_gs.ndim == 0

    seen_gs = []

    def _fake_run(s, b, ow, oi, x_in, gs_arg, oq, os_, scale, renorm, apply_s):
        seen_gs.append(gs_arg)

    monkeypatch.setattr(sigmoid_topk_nvfp4_quant, "covered", lambda *a, **kw: True)
    monkeypatch.setattr(sigmoid_topk_nvfp4_quant, "available", lambda *a, **kw: True)
    monkeypatch.setattr(
        sigmoid_topk_nvfp4_quant, "_compile_target_compatible", lambda *a, **kw: True
    )
    monkeypatch.setattr(
        sigmoid_topk_nvfp4_quant,
        "_jit_module",
        lambda: SimpleNamespace(run=_fake_run),
    )

    try:
        route_quant_handoff.stage(x, nvfp4_global_scale=scalar_gs)
        res = route_quant_handoff.try_sigmoid_topk_nvfp4_quant(
            scores,
            bias,
            8,
            num_fused_shared_experts=0,
            renormalize=True,
            routed_scaling_factor=2.5,
            apply_routed_scaling_factor_on_output=True,
        )
        assert res is not None
        assert len(seen_gs) == 1
        assert seen_gs[0].shape == (1,)
        assert seen_gs[0].data_ptr() == scalar_gs.data_ptr()
        # Consumer takes the published result using the original 0-D scalar parameter.
        hit = route_quant_handoff.take(x, nvfp4_global_scale=scalar_gs)
        assert hit is not None
        assert hit[1].shape == (4, 3072)
        assert hit[2].shape == (4, 384)
    finally:
        route_quant_handoff.clear()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
