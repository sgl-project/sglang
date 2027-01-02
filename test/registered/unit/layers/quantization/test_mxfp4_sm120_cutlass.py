"""SM120 FlashInfer MXFP8-by-MXFP4 MoE integration test."""

from __future__ import annotations

import builtins
import importlib
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=76, stage="base-b", runner_config="1-gpu-small")


@pytest.fixture
def stated_tp_group():
    """Provide a TP-group placeholder for kernels with mocked symmetric memory."""
    from sglang.srt.runtime_context import get_parallel

    with get_parallel().override(tp_group=None):
        yield


def _random_weights(num_experts: int, hidden: int, intermediate: int):
    generator = torch.Generator(device="cuda").manual_seed(0)
    w13 = torch.randint(
        -128,
        128,
        (num_experts, 2 * intermediate, hidden // 2),
        dtype=torch.int8,
        device="cuda",
        generator=generator,
    )
    w2 = torch.randint(
        -128,
        128,
        (num_experts, hidden, intermediate // 2),
        dtype=torch.int8,
        device="cuda",
        generator=generator,
    )
    w13_scale_u8 = torch.randint(
        125,
        130,
        (num_experts, 2 * intermediate, hidden // 32),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    w2_scale_u8 = torch.randint(
        125,
        130,
        (num_experts, hidden, intermediate // 32),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    return (
        w13,
        w2,
        w13_scale_u8.view(torch.float8_e8m0fnu),
        w2_scale_u8.view(torch.float8_e8m0fnu),
    )


def test_cutlass_adapter_import_does_not_require_flashinfer(monkeypatch):
    module_name = "sglang.srt.layers.quantization.mxfp4_flashinfer_cutlass_moe"
    # Load the package before blocking FlashInfer so this test isolates the
    # adapter import exercised by non-CUDA backends.
    importlib.import_module("sglang.srt.layers.quantization")
    cached_module = sys.modules.pop(module_name, None)
    real_import = builtins.__import__

    def import_without_flashinfer(name, *args, **kwargs):
        if name == "flashinfer" or name.startswith("flashinfer."):
            raise ModuleNotFoundError("No module named 'flashinfer'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_flashinfer)
    try:
        module = importlib.import_module(module_name)
        assert hasattr(module, "Mxfp4FlashinferCutlassMoEMethod")
    finally:
        sys.modules.pop(module_name, None)
        if cached_module is not None:
            sys.modules[module_name] = cached_module


def test_dsv4_sm120_load_contract(monkeypatch, request):
    import sglang.srt.layers.quantization.mxfp4_flashinfer_cutlass_moe as adapter_module
    from sglang.srt.runtime_context import get_context

    platform = override_platform(is_sm120=True)
    platform.install()
    request.addfinalizer(platform.restore)

    captured = {}

    class _Fp8Method:
        def create_weights(self, *args, **kwargs):
            captured.update(kwargs)

    with get_context().override_server_args(flashinfer_mxfp4_moe_precision="default"):
        method = adapter_module.Mxfp4FlashinferCutlassMoEMethod(_Fp8Method(), "test")
    method.create_weights(
        SimpleNamespace(),
        num_experts=4,
        hidden_size=256,
        intermediate_size_per_partition=256,
        params_dtype=torch.bfloat16,
    )

    assert method.load_up_proj_weight_first
    assert captured["fp4_scale_dtype"] == torch.float8_e8m0fnu


def test_dsv4_sm120_matches_direct_flashinfer(monkeypatch, stated_tp_group):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM120 required")
    pytest.importorskip("flashinfer.fused_moe")

    from flashinfer import block_scale_interleave, mxfp8_quantize
    from flashinfer.fused_moe import cutlass_fused_moe
    from flashinfer.fused_moe.core import ActivationType

    import sglang.srt.layers.moe.moe_runner.flashinfer_cutlass as runner_module
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.quantization.mxfp4_flashinfer_cutlass_moe import (
        Mxfp4FlashinferCutlassMoEMethod,
    )
    from sglang.srt.runtime_context import get_context

    monkeypatch.setattr(
        runner_module, "use_symmetric_memory", lambda *args, **kwargs: nullcontext()
    )
    monkeypatch.setattr(runner_module, "is_allocation_symmetric", lambda: False)

    num_experts, hidden, intermediate = 4, 256, 256
    w13, w2, w13_scale, w2_scale = _random_weights(num_experts, hidden, intermediate)
    w1, w3 = w13.chunk(2, dim=1)
    w1_scale, w3_scale = w13_scale.chunk(2, dim=1)
    # Simulate FusedMoE's ``load_up_proj_weight_first`` loader contract.
    w31 = torch.cat((w3, w1), dim=1)
    w31_scale = torch.cat(
        (w3_scale.view(torch.uint8), w1_scale.view(torch.uint8)),
        dim=1,
    ).view(torch.float8_e8m0fnu)
    layer = SimpleNamespace(
        w13_weight=torch.nn.Parameter(w31.clone(), requires_grad=False),
        w2_weight=torch.nn.Parameter(w2.clone(), requires_grad=False),
        w13_weight_scale_inv=torch.nn.Parameter(w31_scale.clone(), requires_grad=False),
        w2_weight_scale_inv=torch.nn.Parameter(w2_scale.clone(), requires_grad=False),
        num_local_experts=num_experts,
        moe_tp_size=1,
        moe_tp_rank=0,
        moe_ep_size=1,
        moe_ep_rank=0,
    )

    with get_context().override_server_args(flashinfer_mxfp4_moe_precision="default"):
        method = Mxfp4FlashinferCutlassMoEMethod(
            SimpleNamespace(process_weights_after_loading=lambda layer: None), "test"
        )
    config = MoeRunnerConfig(
        num_experts=num_experts,
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size_per_partition=intermediate,
        top_k=2,
        activation="silu",
        is_gated=True,
        swiglu_limit=10,
    )
    method.create_moe_runner(layer, config)

    w13_parameter = layer.w13_weight
    w2_parameter = layer.w2_weight
    w13_scale_parameter = layer.w13_weight_scale_inv
    w2_scale_parameter = layer.w2_weight_scale_inv
    method.process_weights_after_loading(layer)

    expected_w13_scale = block_scale_interleave(w31_scale.view(torch.uint8)).reshape_as(
        w31_scale
    )
    expected_w2_scale = block_scale_interleave(w2_scale.view(torch.uint8)).reshape_as(
        w2_scale
    )
    assert layer.w13_weight is w13_parameter
    assert layer.w2_weight is w2_parameter
    assert layer.w13_weight_scale_inv is w13_scale_parameter
    assert layer.w2_weight_scale_inv is w2_scale_parameter
    assert torch.equal(layer.w13_weight_scale_inv.view(torch.uint8), expected_w13_scale)
    assert torch.equal(layer.w2_weight_scale_inv.view(torch.uint8), expected_w2_scale)

    generator = torch.Generator(device="cuda").manual_seed(1)
    x = (
        torch.randn(
            8,
            hidden,
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        )
        * 0.1
    )
    logits = torch.randn(
        8,
        num_experts,
        dtype=torch.float32,
        device="cuda",
        generator=generator,
    )
    topk_weights, topk_ids = torch.topk(torch.softmax(logits, dim=-1), 2, dim=-1)
    topk_weights /= topk_weights.sum(dim=-1, keepdim=True)
    topk = StandardTopKOutput(topk_weights, topk_ids.to(torch.int32), logits)
    dispatch_output = StandardDispatchOutput(x, None, topk)

    with get_context().override_server_args():
        actual = method.apply(layer, dispatch_output).hidden_states

    x_quant, x_scale = mxfp8_quantize(
        x,
        is_sf_swizzled_layout=True,
        alignment=32,
    )
    global_scale = torch.ones(num_experts, dtype=torch.float32, device="cuda")
    swiglu_limit = torch.full((num_experts,), 10.0, dtype=torch.float32, device="cuda")
    expected = torch.empty_like(x)
    cutlass_fused_moe(
        input=x_quant,
        token_selected_experts=topk_ids.to(torch.int32),
        token_final_scales=topk_weights,
        fc1_expert_weights=layer.w13_weight.view(torch.int64),
        fc2_expert_weights=layer.w2_weight.view(torch.int64),
        output_dtype=torch.bfloat16,
        quant_scales=[
            layer.w13_weight_scale_inv.view(torch.int32),
            global_scale,
            layer.w2_weight_scale_inv.view(torch.int32),
            global_scale,
        ],
        input_sf=x_scale,
        # Compare the adapter's implicit defaults against the old explicit
        # alpha=1/beta=0 representation.
        swiglu_alpha=torch.ones(num_experts, dtype=torch.float32, device="cuda"),
        swiglu_beta=torch.zeros(num_experts, dtype=torch.float32, device="cuda"),
        swiglu_limit=swiglu_limit,
        use_mxfp8_act_scaling=True,
        activation_type=ActivationType.Swiglu,
        tune_max_num_tokens=8,
        output=expected,
    )

    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    ("config_kwargs", "interleaved", "swiglu_params", "use_swiglu_step"),
    [
        pytest.param(
            {"gemm1_alpha": 1.702, "gemm1_clamp_limit": 7.0},
            True,
            (1.702, 1.0, 7.0),
            False,
            id="gpt-oss",
        ),
        pytest.param({}, False, (None, None, None), False, id="silu"),
        pytest.param(
            {
                "gate_up_interleaved": False,
                "gemm1_alpha": 1.5,
                "gemm1_clamp_limit": 5.0,
            },
            False,
            (1.5, 1.0, 5.0),
            False,
            id="custom-swiglu",
        ),
        pytest.param(
            {"swiglu_limit": 6.0},
            False,
            (1.0, 0.0, 6.0),
            False,
            id="clamped-silu",
        ),
        pytest.param(
            {"gemm1_clamp_limit": 2.0},
            False,
            (1.0, 0.0, 2.0),
            True,
            id="post-silu-clamp",
        ),
    ],
)
def test_sm120_padding_layout_and_kernel(
    monkeypatch,
    stated_tp_group,
    config_kwargs,
    interleaved,
    swiglu_params,
    use_swiglu_step,
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM120 required")
    pytest.importorskip("flashinfer.fused_moe")

    from flashinfer import block_scale_interleave, mxfp8_quantize
    from flashinfer.fused_moe import cutlass_fused_moe
    from flashinfer.fused_moe.core import ActivationType

    import sglang.srt.layers.moe.moe_runner.flashinfer_cutlass as runner_module
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
    from sglang.srt.runtime_context import get_context

    monkeypatch.setattr(
        runner_module, "use_symmetric_memory", lambda *args, **kwargs: nullcontext()
    )
    monkeypatch.setattr(runner_module, "is_allocation_symmetric", lambda: False)

    num_experts, hidden, intermediate = 4, 160, 160
    padded_hidden = padded_intermediate = 256
    w13, w2, w13_scale, w2_scale = _random_weights(num_experts, hidden, intermediate)
    generator = torch.Generator(device="cuda").manual_seed(2)
    w13_bias = torch.randn(
        num_experts,
        2 * intermediate,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    w2_bias = torch.randn(
        num_experts,
        hidden,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    layer = SimpleNamespace(
        w13_weight=torch.nn.Parameter(
            w13.view(torch.uint8).clone(), requires_grad=False
        ),
        w2_weight=torch.nn.Parameter(w2.view(torch.uint8).clone(), requires_grad=False),
        w13_weight_scale=torch.nn.Parameter(
            w13_scale.view(torch.uint8).clone(), requires_grad=False
        ),
        w2_weight_scale=torch.nn.Parameter(
            w2_scale.view(torch.uint8).clone(), requires_grad=False
        ),
        w13_weight_bias=torch.nn.Parameter(w13_bias.clone(), requires_grad=False),
        w2_weight_bias=torch.nn.Parameter(w2_bias.clone(), requires_grad=False),
        num_local_experts=num_experts,
        moe_tp_size=1,
        moe_tp_rank=0,
        moe_ep_size=1,
        moe_ep_rank=0,
    )

    method = Mxfp4MoEMethod.__new__(Mxfp4MoEMethod)
    method._fi_kernel = "cutlass_sm120"
    method.num_experts = num_experts
    method.hidden_size = hidden
    method.intermediate_size_per_partition = intermediate
    method._padded_hidden = padded_hidden
    method._padded_intermediate = padded_intermediate
    config = MoeRunnerConfig(
        num_experts=num_experts,
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size_per_partition=intermediate,
        top_k=4,
        activation="silu",
        is_gated=True,
        **config_kwargs,
    )
    # The fused func reads the layer's MoE placement off the config.
    config.layer = layer
    method.moe_runner_config = config
    method.runner = MoeRunner(MoeRunnerBackend.FLASHINFER_MXFP4, config)
    method._process_weights_for_sm120_cutlass(layer)

    gate = slice(0, None, 2) if interleaved else slice(intermediate)
    up = slice(1, None, 2) if interleaved else slice(intermediate, None)
    gate_out = slice(padded_intermediate, padded_intermediate + intermediate)
    expected_w13 = torch.zeros_like(layer.w13_weight)
    expected_w13[:, :intermediate, : hidden // 2] = w13[:, up]
    expected_w13[:, gate_out, : hidden // 2] = w13[:, gate]
    expected_w13_scale = torch.zeros_like(layer.w13_weight_scale)
    expected_w13_scale[:, :intermediate, : hidden // 32] = w13_scale.view(torch.uint8)[
        :, up
    ]
    expected_w13_scale[:, gate_out, : hidden // 32] = w13_scale.view(torch.uint8)[
        :, gate
    ]
    expected_w13_scale = block_scale_interleave(expected_w13_scale).reshape_as(
        expected_w13_scale
    )
    expected_w13_bias = torch.zeros_like(layer.w13_weight_bias)
    expected_w13_bias[:, :intermediate] = w13_bias[:, up]
    expected_w13_bias[:, gate_out] = w13_bias[:, gate]
    assert torch.equal(layer.w13_weight, expected_w13)
    assert torch.equal(layer.w13_weight_scale, expected_w13_scale)
    assert torch.equal(layer.w13_weight_bias, expected_w13_bias)
    for actual, expected in zip(
        (layer.swiglu_alpha, layer.swiglu_beta, layer.swiglu_limit), swiglu_params
    ):
        if expected is None:
            assert actual is None
        else:
            torch.testing.assert_close(actual, torch.full_like(actual, expected))
    assert method._use_swiglu_step is use_swiglu_step
    assert layer._mxfp4_backend == "flashinfer_cutlass_sm120"

    x = torch.randn(
        8,
        hidden,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    logits = torch.randn(
        8,
        num_experts,
        dtype=torch.float32,
        device="cuda",
        generator=generator,
    )
    topk_weights, topk_ids = torch.topk(torch.softmax(logits, dim=-1), 4, dim=-1)
    topk_weights /= topk_weights.sum(dim=-1, keepdim=True)
    dispatch_output = StandardDispatchOutput(
        x,
        None,
        StandardTopKOutput(topk_weights, topk_ids.to(torch.int32), logits),
    )
    with get_context().override_server_args():
        actual = method._apply_sm120_cutlass(layer, dispatch_output).hidden_states

    x_padded = torch.nn.functional.pad(x, (0, padded_hidden - hidden))
    x_quant, x_scale = mxfp8_quantize(
        x_padded, is_sf_swizzled_layout=True, alignment=32
    )
    expected = torch.empty(
        x.shape[0], padded_hidden, dtype=torch.bfloat16, device="cuda"
    )
    cutlass_fused_moe(
        input=x_quant,
        token_selected_experts=topk_ids.to(torch.int32),
        token_final_scales=topk_weights,
        fc1_expert_weights=layer.w13_weight.view(torch.int64),
        fc2_expert_weights=layer.w2_weight.view(torch.int64),
        output_dtype=torch.bfloat16,
        quant_scales=[
            layer.w13_weight_scale.view(torch.int32),
            layer.mxfp4_weight_global_scale,
            layer.w2_weight_scale.view(torch.int32),
            layer.mxfp4_weight_global_scale,
        ],
        input_sf=x_scale,
        fc1_expert_biases=layer.w13_weight_bias,
        fc2_expert_biases=layer.w2_weight_bias,
        swiglu_alpha=layer.swiglu_alpha,
        swiglu_beta=layer.swiglu_beta,
        swiglu_limit=layer.swiglu_limit,
        use_w4_group_scaling=False,
        use_mxfp8_act_scaling=True,
        activation_type=(
            ActivationType.SwigluStep if use_swiglu_step else ActivationType.Swiglu
        ),
        tune_max_num_tokens=8,
        output=expected,
    )
    assert torch.equal(actual, expected[:, :hidden].contiguous())


def test_sm120_cutlass_situ_contract_and_overrides(monkeypatch, request):
    import sglang.srt.arg_groups.model_overrides.kimi_k3 as k3_overrides
    import sglang.srt.layers.moe.moe_runner.flashinfer_cutlass as runner_module
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
    from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
    from sglang.srt.runtime_context import get_context, get_flags

    platform = override_platform(
        is_sm120=True, is_sm100=False, is_sm90=False, device_sm=121
    )
    platform.install()
    request.addfinalizer(platform.restore)

    monkeypatch.setattr(runner_module, "flashinfer_cutlass_supports_situ", lambda: True)
    monkeypatch.setattr(k3_overrides, "_is_mxfp4_pack_quantized", lambda cfg: True)

    hf_config = SimpleNamespace(
        text_config=SimpleNamespace(hidden_act="situ"),
        hidden_act="situ",
    )
    server_auto = SimpleNamespace(moe_runner_backend="auto")
    assert k3_overrides._kimi_k3_moe_runner_overrides(server_auto, hf_config) == {
        "moe_runner_backend": "flashinfer_mxfp4"
    }
    server_explicit = SimpleNamespace(moe_runner_backend="flashinfer_mxfp4")
    assert k3_overrides._kimi_k3_moe_runner_overrides(server_explicit, hf_config) == {}

    with (
        get_flags().moe.override(
            runner_backend=MoeRunnerBackend.FLASHINFER_MXFP4,
            a2a_backend=MoeA2ABackend.NONE,
        ),
        get_context().override_server_args(
            moe_runner_backend="flashinfer_mxfp4",
            moe_a2a_backend="none",
            flashinfer_mxfp4_moe_precision="default",
        ),
    ):
        method = Mxfp4MoEMethod(prefix="test")
        assert method._fi_kernel == "cutlass_sm120"
        assert method.fuse_routed_scaling_factor_in_topk is True
        assert method.with_bias is False
        assert method.runs_trtllm_situ_routed() is False
        config = MoeRunnerConfig(
            num_experts=4,
            num_local_experts=4,
            hidden_size=256,
            intermediate_size_per_partition=256,
            top_k=2,
            activation="situ",
            gemm1_alpha=4.0,
            gemm1_clamp_limit=25.0,
            gate_up_interleaved=False,
        )
        method.create_moe_runner(SimpleNamespace(), config)

        captured_info = {}
        method.runner = SimpleNamespace(
            run=lambda dispatch_output, quant_info: captured_info.setdefault(
                "info", quant_info
            )
        )
        dummy = torch.zeros(1)
        situ_b = torch.full((4,), 4.0)
        situ_lb = torch.full((4,), 25.0)
        layer = SimpleNamespace(
            w13_weight=dummy,
            w2_weight=dummy,
            w13_weight_scale=dummy,
            w2_weight_scale=dummy,
            mxfp4_weight_global_scale=dummy,
            w13_weight_bias=dummy,
            w2_weight_bias=dummy,
            swiglu_alpha=None,
            swiglu_beta=None,
            swiglu_limit=None,
            situ_beta=situ_b,
            situ_linear_beta=situ_lb,
        )
        method._padded_hidden = 256
        method._apply_sm120_cutlass(layer, SimpleNamespace())
        assert captured_info["info"].w13_bias is None
        assert captured_info["info"].w2_bias is None
        assert captured_info["info"].situ_beta is situ_b
        assert captured_info["info"].situ_linear_beta is situ_lb

    # Older FlashInfer without ActivationType.Situ fails closed cleanly.
    monkeypatch.setattr(
        runner_module, "flashinfer_cutlass_supports_situ", lambda: False
    )
    assert k3_overrides._kimi_k3_moe_runner_overrides(server_auto, hf_config) == {}
    with pytest.raises(RuntimeError, match="SwiGLU instead of SiTU"):
        k3_overrides._kimi_k3_moe_runner_overrides(server_explicit, hf_config)


def test_sm120_cutlass_situ_matches_direct_flashinfer(monkeypatch, stated_tp_group):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM120 required")
    pytest.importorskip("flashinfer.fused_moe")

    import sglang.srt.layers.moe.moe_runner.flashinfer_cutlass as runner_module

    if not runner_module.flashinfer_cutlass_supports_situ():
        pytest.skip("FlashInfer with ActivationType.Situ required")

    from flashinfer import mxfp8_quantize
    from flashinfer.fused_moe import cutlass_fused_moe
    from flashinfer.fused_moe.core import ActivationType

    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
    from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
    from sglang.srt.runtime_context import get_context, get_flags

    monkeypatch.setattr(
        runner_module, "use_symmetric_memory", lambda *args, **kwargs: nullcontext()
    )
    monkeypatch.setattr(runner_module, "is_allocation_symmetric", lambda: False)

    num_experts, hidden, intermediate = 4, 256, 256
    w13, w2, w13_scale, w2_scale = _random_weights(num_experts, hidden, intermediate)
    layer = SimpleNamespace(
        w13_weight=torch.nn.Parameter(
            w13.view(torch.uint8).clone(), requires_grad=False
        ),
        w2_weight=torch.nn.Parameter(w2.view(torch.uint8).clone(), requires_grad=False),
        w13_weight_scale=torch.nn.Parameter(
            w13_scale.view(torch.uint8).clone(), requires_grad=False
        ),
        w2_weight_scale=torch.nn.Parameter(
            w2_scale.view(torch.uint8).clone(), requires_grad=False
        ),
        w13_weight_bias=torch.nn.Parameter(
            torch.zeros(
                num_experts, 2 * intermediate, dtype=torch.bfloat16, device="cuda"
            ),
            requires_grad=False,
        ),
        w2_weight_bias=torch.nn.Parameter(
            torch.zeros(num_experts, hidden, dtype=torch.bfloat16, device="cuda"),
            requires_grad=False,
        ),
        num_local_experts=num_experts,
        moe_tp_size=1,
        moe_tp_rank=0,
        moe_ep_size=1,
        moe_ep_rank=0,
    )

    with (
        get_flags().moe.override(
            runner_backend=MoeRunnerBackend.FLASHINFER_MXFP4,
            a2a_backend=MoeA2ABackend.NONE,
        ),
        get_context().override_server_args(
            moe_runner_backend="flashinfer_mxfp4",
            moe_a2a_backend="none",
            flashinfer_mxfp4_moe_precision="default",
        ),
    ):
        method = Mxfp4MoEMethod(prefix="test")
    method.num_experts = num_experts
    method.hidden_size = hidden
    method.intermediate_size_per_partition = intermediate
    method._padded_hidden = hidden
    method._padded_intermediate = intermediate
    config = MoeRunnerConfig(
        num_experts=num_experts,
        num_local_experts=num_experts,
        hidden_size=hidden,
        intermediate_size_per_partition=intermediate,
        top_k=2,
        activation="situ",
        is_gated=True,
        gate_up_interleaved=False,
        gemm1_alpha=4.0,
        gemm1_clamp_limit=25.0,
    )
    config.layer = layer
    method.moe_runner_config = config
    method.runner = MoeRunner(MoeRunnerBackend.FLASHINFER_MXFP4, config)
    method._process_weights_for_sm120_cutlass(layer)

    assert layer.swiglu_alpha is None
    assert layer.swiglu_beta is None
    assert layer.swiglu_limit is None
    expected_situ_beta = torch.full(
        (num_experts,), 4.0, dtype=torch.float32, device="cuda"
    )
    expected_situ_linear_beta = torch.full(
        (num_experts,), 25.0, dtype=torch.float32, device="cuda"
    )
    assert torch.equal(layer.situ_beta, expected_situ_beta)
    assert torch.equal(layer.situ_linear_beta, expected_situ_linear_beta)

    generator = torch.Generator(device="cuda").manual_seed(7)
    x = (
        torch.randn(8, hidden, dtype=torch.bfloat16, device="cuda", generator=generator)
        * 0.1
    )
    logits = torch.randn(
        8, num_experts, dtype=torch.float32, device="cuda", generator=generator
    )
    topk_weights, topk_ids = torch.topk(torch.softmax(logits, dim=-1), 2, dim=-1)
    topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True)) * 2.827
    dispatch_output = StandardDispatchOutput(
        x,
        None,
        StandardTopKOutput(topk_weights, topk_ids.to(torch.int32), logits),
    )

    with get_context().override_server_args():
        actual = method._apply_sm120_cutlass(layer, dispatch_output).hidden_states

    x_quant, x_scale = mxfp8_quantize(x, is_sf_swizzled_layout=True, alignment=32)
    expected = torch.empty_like(x)
    cutlass_fused_moe(
        input=x_quant,
        token_selected_experts=topk_ids.to(torch.int32),
        token_final_scales=topk_weights,
        fc1_expert_weights=layer.w13_weight.view(torch.int64),
        fc2_expert_weights=layer.w2_weight.view(torch.int64),
        output_dtype=torch.bfloat16,
        quant_scales=[
            layer.w13_weight_scale.view(torch.int32),
            layer.mxfp4_weight_global_scale,
            layer.w2_weight_scale.view(torch.int32),
            layer.mxfp4_weight_global_scale,
        ],
        input_sf=x_scale,
        fc1_expert_biases=None,
        fc2_expert_biases=None,
        use_w4_group_scaling=False,
        use_mxfp8_act_scaling=True,
        activation_type=ActivationType.Situ,
        situ_beta=expected_situ_beta,
        situ_linear_beta=expected_situ_linear_beta,
        tune_max_num_tokens=8,
        output=expected,
    )
    assert torch.equal(actual, expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
