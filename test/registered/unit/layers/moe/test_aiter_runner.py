import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

import sglang.srt.layers.moe.moe_runner.aiter as aiter_runner
from sglang.srt.environ import envs
from sglang.srt.layers import zero_copy_context
from sglang.srt.layers.moe.moe_runner.aiter import (
    AiterMoeQuantInfo,
    AiterQuantType,
    AiterRunnerCore,
    AiterRunnerInput,
)
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=7, suite="extra-test-cpu-intel")


def _runner_input():
    topk_ids = torch.tensor([[0, 1]], dtype=torch.int32)
    return AiterRunnerInput(
        hidden_states=torch.zeros((1, 4), dtype=torch.bfloat16),
        topk_ids=topk_ids,
        topk_weights=torch.ones(topk_ids.shape, dtype=torch.float32),
        quant_type=AiterQuantType.PER_1X32,
    )


def _quant_info(**overrides):
    kwargs = {
        "w13_weight": torch.empty((2, 8, 2)),
        "w2_weight": torch.empty((2, 4, 2)),
        "quant_type": AiterQuantType.PER_1X32,
    }
    kwargs.update(overrides)
    return AiterMoeQuantInfo(**kwargs)


def _install_fake_aiter(monkeypatch, fused_moe):
    fake_aiter = ModuleType("aiter")
    fake_aiter.__path__ = []
    fake_aiter.ActivationType = SimpleNamespace(Silu="Silu")
    fake_aiter.QuantType = SimpleNamespace(per_1x32="per_1x32")
    fake_aiter.dtypes = SimpleNamespace(fp8=torch.float8_e4m3fn, fp4x2=torch.uint8)

    fake_fused_moe = ModuleType("aiter.fused_moe")
    fake_fused_moe.fused_moe = fused_moe

    fake_ops = ModuleType("aiter.ops")
    fake_ops.__path__ = []
    fake_flydsl = ModuleType("aiter.ops.flydsl")
    fake_flydsl.__path__ = []
    fake_moe_common = ModuleType("aiter.ops.flydsl.moe_common")
    fake_moe_common.GateMode = SimpleNamespace(
        INTERLEAVE=SimpleNamespace(value="INTERLEAVE"),
        SEPARATED=SimpleNamespace(value="SEPARATED"),
    )

    monkeypatch.setitem(sys.modules, "aiter", fake_aiter)
    monkeypatch.setitem(sys.modules, "aiter.fused_moe", fake_fused_moe)
    monkeypatch.setitem(sys.modules, "aiter.ops", fake_ops)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl", fake_flydsl)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.moe_common", fake_moe_common)
    fake_contract = ModuleType("aiter.fhmoe_contract")
    fake_contract.FHMOE_BUFFER_MAX_BYTES = (1 << 32) - 1
    monkeypatch.setitem(sys.modules, "aiter.fhmoe_contract", fake_contract)


def test_aiter_runner_forwards_no_combine_and_extra_fused_moe_kwargs(monkeypatch):
    captured = {}

    def fused_moe(**kwargs):
        captured.update(kwargs)
        return kwargs["hidden_states"]

    _install_fake_aiter(monkeypatch, fused_moe)
    monkeypatch.setattr(
        aiter_runner, "_aiter_fused_moe_supports_no_combine", lambda: True
    )

    runner = AiterRunnerCore(MoeRunnerConfig(activation="silu", no_combine=True))

    runner.run(
        _runner_input(),
        _quant_info(fused_moe_kwargs={"custom_fused_moe_kwarg": "enabled"}),
        running_state={},
    )

    assert captured["activation"] == "Silu"
    assert captured["quant_type"] == "per_1x32"
    assert captured["no_combine"] is True
    assert captured["custom_fused_moe_kwarg"] == "enabled"


def test_aiter_runner_pins_interleaved_fp4_activations_to_fp8(monkeypatch):
    captured = {}

    def fused_moe(**kwargs):
        captured.update(kwargs)
        return kwargs["hidden_states"]

    _install_fake_aiter(monkeypatch, fused_moe)
    monkeypatch.setattr(aiter_runner, "is_gfx95_supported", lambda: True)
    runner = AiterRunnerCore(MoeRunnerConfig(activation="silu"))

    runner.run(
        _runner_input(),
        _quant_info(
            fp8_activations=True,
            fused_moe_kwargs={"gate_mode": "INTERLEAVE"},
        ),
        running_state={},
    )

    assert captured["quant_dtype_a"] == torch.float8_e4m3fn


def test_aiter_runner_rejects_no_combine_when_fused_moe_does_not_support_it(
    monkeypatch,
):
    monkeypatch.setattr(
        aiter_runner, "_aiter_fused_moe_supports_no_combine", lambda: False
    )
    runner = AiterRunnerCore(MoeRunnerConfig(no_combine=True))

    with pytest.raises(NotImplementedError, match="no_combine=True"):
        runner.run(_runner_input(), _quant_info(), running_state={})


def test_aiter_runner_preserves_no_combine_rank_for_empty_input(monkeypatch):
    monkeypatch.setattr(
        aiter_runner, "_aiter_fused_moe_supports_no_combine", lambda: True
    )
    runner = AiterRunnerCore(MoeRunnerConfig(no_combine=True))
    runner_input = _runner_input()
    runner_input.hidden_states = torch.zeros((0, 4), dtype=torch.bfloat16)
    runner_input.topk_ids = torch.zeros((0, 2), dtype=torch.int32)
    runner_input.topk_weights = torch.zeros((0, 2), dtype=torch.float32)

    output = runner.run(runner_input, _quant_info(), running_state={})

    assert output.hidden_states.shape == (0, 2, 4)


@pytest.mark.parametrize("supports_output", [False, True])
def test_aiter_runner_uses_epv2_output_when_kernel_supports_it(
    monkeypatch, supports_output
):
    def fused_moe(hidden_states, output=None, **kwargs):
        result = hidden_states + 2
        if output is not None:
            output.copy_(result)
            return output
        return result

    _install_fake_aiter(monkeypatch, fused_moe)
    monkeypatch.setattr(
        aiter_runner, "_aiter_fused_moe_supports_output", lambda: supports_output
    )
    runner_input = _runner_input()
    runner_input.hidden_states.fill_(1)
    runner_input.output = torch.zeros_like(runner_input.hidden_states)
    runner = AiterRunnerCore(MoeRunnerConfig(activation="silu"))

    result = runner.run(runner_input, _quant_info(), running_state={}).hidden_states

    torch.testing.assert_close(result, torch.full_like(result, 3))
    assert (result.data_ptr() == runner_input.output.data_ptr()) == supports_output
    torch.testing.assert_close(
        runner_input.output,
        torch.full_like(result, 3 if supports_output else 0),
    )


def _fused_moe_writing_threes(hidden_states, w2, output=None, **kwargs):
    result = torch.full(
        (hidden_states.shape[0], w2.shape[1]), 3.0, dtype=hidden_states.dtype
    )
    if output is not None:
        output.copy_(result)
        return output
    return result


@pytest.mark.parametrize(
    "published_shape,expect_zero_copy",
    [((1, 4), True), ((2, 4), False), ((1, 8), False)],
)
def test_aiter_runner_writes_into_published_moe_output(
    monkeypatch, published_shape, expect_zero_copy
):
    """fused_moe raises on an output buffer unlike the one it would allocate,
    so only a published buffer of shape (M, w2.shape[1]) may be passed."""
    _install_fake_aiter(monkeypatch, _fused_moe_writing_threes)
    monkeypatch.setattr(aiter_runner, "_aiter_fused_moe_supports_output", lambda: True)
    runner = AiterRunnerCore(MoeRunnerConfig(activation="silu"))
    published = torch.zeros(published_shape, dtype=torch.bfloat16)

    with zero_copy_context.set_moe_output(published):
        result = runner.run(
            _runner_input(), _quant_info(), running_state={}
        ).hidden_states

    torch.testing.assert_close(result, torch.full_like(result, 3))
    assert (result.data_ptr() == published.data_ptr()) == expect_zero_copy


def test_aiter_runner_prefers_epv2_output_over_published_moe_output(monkeypatch):
    _install_fake_aiter(monkeypatch, _fused_moe_writing_threes)
    monkeypatch.setattr(aiter_runner, "_aiter_fused_moe_supports_output", lambda: True)
    runner = AiterRunnerCore(MoeRunnerConfig(activation="silu"))
    runner_input = _runner_input()
    runner_input.output = torch.zeros((1, 4), dtype=torch.bfloat16)
    published = torch.zeros((1, 4), dtype=torch.bfloat16)

    with zero_copy_context.set_moe_output(published):
        result = runner.run(runner_input, _quant_info(), running_state={}).hidden_states

    assert result.data_ptr() == runner_input.output.data_ptr()
    torch.testing.assert_close(published, torch.zeros_like(published))


@pytest.mark.parametrize(
    "low_latency,recv_cap,expected_rows",
    [(False, 0, 16), (False, 32, 16), (True, 5, 5)],
)
def test_mori_pre_permute_consumes_dispatcher_cap(
    monkeypatch, low_latency, recv_cap, expected_rows
):
    from sglang.srt.layers.moe.token_dispatcher.moriep import (
        MoriEPLLDispatchOutput,
        MoriEPNormalDispatchOutput,
    )

    fake_utils = ModuleType("sglang.kernels.ops.quantization.rocm_upscale")
    fake_utils.upscale = None
    fake_utils.upscale_mxfp4 = None
    monkeypatch.setitem(sys.modules, fake_utils.__name__, fake_utils)
    output_type = MoriEPLLDispatchOutput if low_latency else MoriEPNormalDispatchOutput
    hidden = torch.zeros((16, 4), dtype=torch.bfloat16)
    scales = torch.ones((16, 1))
    ids = torch.zeros((16, 2), dtype=torch.int32)
    weights = torch.ones((16, 2))
    kwargs = {} if low_latency else {"expert_output": torch.empty_like(hidden)}
    dispatched = output_type(
        hidden_states=hidden,
        hidden_states_scale=scales,
        topk_ids=ids,
        topk_weights=weights,
        num_recv_tokens_per_expert=torch.tensor([5]),
        origin_topk_ids=ids[:2],
        origin_topk_weights=weights[:2],
        out_dtype=torch.bfloat16,
        recv_cap=recv_cap,
        **kwargs,
    )
    quant_info = _quant_info(quant_type=AiterQuantType.NONE)
    state = {}
    # The dispatcher owns the override. The runner must not read it again.
    with envs.SGLANG_MORI_MOE_MAX_INPUT_TOKENS.override(3):
        result = aiter_runner._pre_permute_deepep_to_aiter(
            dispatched, quant_info, MoeRunnerConfig(), state
        )
    assert result.hidden_states.shape[0] == expected_rows
    assert result.topk_ids.shape[0] == expected_rows
    assert result.topk_weights.shape[0] == expected_rows
    assert result.a1_scale.shape[0] == expected_rows
    assert result.hidden_states.data_ptr() == hidden.data_ptr()
    assert state["aiter_combine_topk_ids"] is dispatched.origin_topk_ids
    if not low_latency:
        assert result.output.shape[0] == expected_rows
        assert result.output.data_ptr() == dispatched.expert_output.data_ptr()


def _deterministic_mode(monkeypatch, enabled):
    monkeypatch.setattr(
        aiter_runner, "deterministic_inference_enabled", lambda: enabled
    )


_SWIGLU_OAI = dict(
    activation="silu", gemm1_alpha=1.702, gemm1_beta=1.0, gemm1_clamp_limit=7.0
)


def test_aiter_runner_without_a_server_keeps_the_default_path(monkeypatch):
    """A runner driven outside a server (kernel tests, tools) publishes no exec
    namespace: the deterministic check must read that as off, not raise."""
    captured = {}

    def fused_moe(**kwargs):
        captured.update(kwargs)
        return kwargs["hidden_states"]

    _install_fake_aiter(monkeypatch, fused_moe)
    sys.modules["aiter"].ActivationType = SimpleNamespace(Silu="Silu", Swiglu="Swiglu")
    monkeypatch.setattr(aiter_runner, "is_gfx95_supported", lambda: True)
    monkeypatch.setattr(aiter_runner, "_SMALLM_MOE_ON", False)
    AiterRunnerCore(MoeRunnerConfig(**_SWIGLU_OAI)).run(
        _runner_input(),
        _quant_info(
            w13_weight=torch.empty((2, 1024, 256), dtype=torch.uint8),
            w2_weight=torch.empty((2, 512, 256), dtype=torch.uint8),
            fused_moe_kwargs={"gate_mode": "INTERLEAVE"},
        ),
        running_state={},
    )
    assert "deterministic" not in captured


# The deterministic MXFP4 experts AITER takes; each case changes one condition.
_DET_BASE = dict(
    deterministic_mode=True,
    activation="swiglu_oai",
    quant_type=AiterQuantType.PER_1X32,
    weight_dtype=torch.uint8,  # the fake aiter's fp4x2
    gate_mode="INTERLEAVE",
    hidden=512,
    a13_scale=None,
    a2_scale=None,
    stage2_scatter=None,
    expert_mask=None,
    out_dtype=torch.bfloat16,
    supports_option=True,
)


@pytest.mark.parametrize(
    "change, expected",
    [
        ({}, True),  # gpt-oss: SwiGLU-OAI MXFP4 experts
        ({"activation": "swiglu"}, True),
        ({"activation": "silu"}, True),  # gated SiLU (GLM-5.3)
        ({"deterministic_mode": False}, False),  # normal mode is unchanged
        # other 1-byte experts keep the default path: AITER's option refuses them
        ({"weight_dtype": torch.float8_e4m3fn}, False),  # MXFP8 / FP8 weights
        ({"quant_type": AiterQuantType.PER_TOKEN}, False),  # per-token FP8
        ({"gate_mode": "SEPARATED"}, False),  # separated gate/up layout
        ({"gate_mode": None}, False),
        ({"a13_scale": torch.ones(1)}, False),  # prequantized activations (W4A8)
        ({"a2_scale": torch.ones(1)}, False),  # a static second-stage scale
        ({"stage2_scatter": torch.zeros(1)}, False),  # a scattered second stage
        ({"out_dtype": torch.float16}, False),
        ({"hidden": 2880}, False),  # not a multiple of 512
        ({"hidden": 16384}, False),  # wider than the fused quantize-and-sort
        ({"activation": "ungated_silu"}, False),
        ({"expert_mask": torch.ones(2)}, False),  # expert parallel
        ({"supports_option": False}, False),  # AITER without the option
    ],
)
def test_aiter_runner_requests_deterministic_mxfp4_moe(monkeypatch, change, expected):
    """Deterministic mode asks for fused_moe(deterministic=True) only for experts
    AITER's option runs; any other experts would make it raise at the first
    forward, so they keep the default path."""
    case = {**_DET_BASE, **change}
    captured = {}

    def fused_moe(**kwargs):
        captured.update(kwargs)
        return kwargs["hidden_states"]

    _install_fake_aiter(monkeypatch, fused_moe)
    sys.modules["aiter"].ActivationType = SimpleNamespace(Silu="Silu", Swiglu="Swiglu")
    _deterministic_mode(monkeypatch, case["deterministic_mode"])
    monkeypatch.setattr(aiter_runner, "is_gfx95_supported", lambda: True)
    monkeypatch.setattr(
        aiter_runner,
        "_aiter_fused_moe_supports_deterministic",
        lambda: case["supports_option"],
    )
    monkeypatch.setattr(aiter_runner, "_SMALLM_MOE_ON", False)
    config = {
        "swiglu_oai": MoeRunnerConfig(**_SWIGLU_OAI),
        "swiglu": MoeRunnerConfig(activation="swiglu"),
        "silu": MoeRunnerConfig(activation="silu"),
        "ungated_silu": MoeRunnerConfig(activation="silu", is_gated=False),
    }[case["activation"]]
    runner_input = _runner_input()
    runner_input.output_dtype = case["out_dtype"]
    hidden, inter = case["hidden"], 512
    dtype = case["weight_dtype"]

    AiterRunnerCore(config).run(
        runner_input,
        _quant_info(
            w13_weight=torch.empty((2, 2 * inter, hidden // 2), dtype=dtype),
            w2_weight=torch.empty((2, hidden, inter // 2), dtype=dtype),
            quant_type=case["quant_type"],
            a13_scale=case["a13_scale"],
            a2_scale=case["a2_scale"],
            expert_mask=case["expert_mask"],
            fused_moe_kwargs={
                **(
                    {}
                    if case["gate_mode"] is None
                    else {"gate_mode": case["gate_mode"]}
                ),
                **(
                    {}
                    if case["stage2_scatter"] is None
                    else {"stage2_scatter": case["stage2_scatter"]}
                ),
            }
            or None,
        ),
        running_state={},
    )

    assert captured.get("deterministic", False) is expected
    # Deterministic mode passes its one activation dtype explicitly.
    assert (captured.get("quant_dtype_a") == torch.float8_e4m3fn) is expected


@pytest.mark.parametrize(
    "gate_mode,expected_upscale", [("interleave", True), ("separated", False)]
)
def test_mori_fp4_receive_uses_effective_gate_mode(
    monkeypatch, gate_mode, expected_upscale
):
    from sglang.srt.layers.moe.token_dispatcher.moriep import (
        MoriEPNormalDispatchOutput,
    )

    upscale_calls = []
    fake_utils = ModuleType("sglang.kernels.ops.quantization.rocm_upscale")
    fake_utils.upscale = None

    def upscale_mxfp4(hidden_states, scale, num_local_tokens, output_dtype):
        upscale_calls.append((hidden_states, scale, num_local_tokens, output_dtype))
        return torch.zeros((hidden_states.shape[0], 4), dtype=output_dtype)

    fake_utils.upscale_mxfp4 = upscale_mxfp4
    monkeypatch.setitem(sys.modules, fake_utils.__name__, fake_utils)

    hidden = torch.empty((16, 2), dtype=torch.float4_e2m1fn_x2)
    scales = torch.ones((16, 1))
    ids = torch.zeros((16, 2), dtype=torch.int32)
    weights = torch.ones((16, 2))
    dispatched = MoriEPNormalDispatchOutput(
        hidden_states=hidden,
        hidden_states_scale=scales,
        topk_ids=ids,
        topk_weights=weights,
        num_recv_tokens_per_expert=torch.tensor([5]),
        origin_topk_ids=ids[:2],
        origin_topk_weights=weights[:2],
        out_dtype=torch.bfloat16,
        recv_cap=0,
        expert_output=torch.empty((16, 4), dtype=torch.bfloat16),
    )
    quant_info = _quant_info(
        quant_type=AiterQuantType.PER_1X32,
        swiglu_limit=0.0,
        fused_moe_kwargs={"gate_mode": gate_mode},
    )

    result = aiter_runner._pre_permute_deepep_to_aiter(
        dispatched, quant_info, MoeRunnerConfig(), {}
    )

    assert bool(upscale_calls) is expected_upscale
    assert result.hidden_states.dtype == (
        torch.bfloat16 if expected_upscale else torch.float4_e2m1fn_x2
    )
    assert (result.a1_scale is None) is expected_upscale


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
