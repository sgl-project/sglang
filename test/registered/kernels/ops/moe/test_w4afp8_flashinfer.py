"""SM90 W4AFP8 adapter and kernel checks without a distributed process group."""

# ruff: noqa: E402

import copy
import dataclasses
import importlib.util
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as runner
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import (
    MoeA2ABackend,
    MoeRunnerBackend,
    filter_moe_weight_param_global_expert,
)
from sglang.srt.layers.offloader import OffloaderV1
from sglang.srt.layers.quantization.w4afp8 import W4AFp8Config, W4AFp8MoEMethod
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _unsupported_derived_weight_cache_error,
)
from sglang.srt.model_loader import loader
from sglang.srt.runtime_context import get_context

# Python's stdlib also has a `test` package; load the existing reference by path.
_spec = importlib.util.spec_from_file_location(
    "w4afp8_reference",
    Path(__file__).resolve().parents[4] / "manual/quant/test_cutlass_w4a8_moe.py",
)
_reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_reference)
pack_int4_values_to_int8 = _reference.pack_int4_values_to_int8


@pytest.fixture(autouse=True)
def require_sm90_flashinfer():
    pytest.importorskip("flashinfer.fused_moe")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Requires SM90")


@pytest.fixture(autouse=True)
def server_args():
    # The runner sizes FlashInfer's tune range from the prefill chunk.
    with get_context().override_server_args(chunked_prefill_size=8192):
        yield


def make_layer(ep_size=1, ep_rank=0, hidden=6144, intermediate=None, experts=256):
    """Build both adapters from identical checkpoint-layout tensors."""
    intermediate = intermediate or (256 if ep_size == 1 else 2048)
    torch.manual_seed(42)
    local_e = experts // ep_size
    w1 = torch.randint(
        -8, 8, (local_e, 2 * intermediate, hidden), device="cuda", dtype=torch.int8
    )
    w2 = torch.randint(
        -8, 8, (local_e, hidden, intermediate), device="cuda", dtype=torch.int8
    )
    s1 = (
        torch.randn(
            local_e,
            2 * intermediate,
            hidden // 128,
            device="cuda",
            dtype=torch.bfloat16,
        )
        * 0.005
    )
    s2 = (
        torch.randn(
            local_e, hidden, intermediate // 128, device="cuda", dtype=torch.bfloat16
        )
        * 0.005
    )
    a1 = torch.tensor([0.75], device="cuda")
    a2 = torch.tensor([1.25], device="cuda")
    methods = []
    for backend in (MoeRunnerBackend.CUTLASS, MoeRunnerBackend.FLASHINFER_CUTLASS):
        method, layer, config = new_adapter(
            backend, ep_size, ep_rank, hidden, intermediate, local_e
        )
        packed = pack_int4_values_to_int8(w1)
        scale = s1
        if method.use_flashinfer:
            packed = torch.cat(packed.chunk(2, dim=1)[::-1], dim=1)
            scale = torch.cat(scale.chunk(2, dim=1)[::-1], dim=1)
            assert not hasattr(method, "expert_offsets")
        layer.w13_weight.data.copy_(packed)
        layer.w2_weight.data.copy_(pack_int4_values_to_int8(w2))
        layer.w13_weight_scale_inv.data.copy_(scale)
        layer.w2_weight_scale_inv.data.copy_(s2)
        layer.w13_input_scale.data.fill_(a1.item())
        layer.w2_input_scale.data.fill_(a2.item())
        method.process_weights_after_loading(layer)
        methods.append((method, layer))
    return methods, (w1, w2, s1, s2, a1, a2), config


def new_adapter(backend, ep_size, ep_rank, hidden, intermediate, local_e):
    """Create an adapter's weights without loading checkpoint values."""
    method = W4AFp8MoEMethod(W4AFp8Config())
    layer = torch.nn.Module()
    layer.moe_tp_size = 8 if ep_size == 1 else 1
    layer.moe_tp_rank = 3 if ep_size == 1 else 0
    layer.moe_ep_size, layer.moe_ep_rank = ep_size, ep_rank
    config = MoeRunnerConfig(
        activation="silu", is_gated=True, routed_scaling_factor=1.5, layer=layer
    )
    with (
        torch.device("cuda"),
        patch(
            "sglang.srt.layers.moe.utils.get_moe_runner_backend",
            return_value=backend,
        ),
        patch(
            "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
            return_value=MoeA2ABackend.NONE,
        ),
    ):
        method.create_weights(
            layer,
            local_e,
            hidden,
            intermediate,
            torch.bfloat16,
            weight_loader=lambda *a: None,
        )
    method.moe_runner_config = config
    return method, layer, config


def make_dispatch(start=0):
    x = torch.randn(8, 6144, device="cuda", dtype=torch.bfloat16)
    ids = (torch.arange(8, device="cuda", dtype=torch.int32) + start).expand(8, 8)
    scores = torch.full((8, 8), 0.125, device="cuda")
    return StandardDispatchOutput(
        x, None, StandardTopKOutput(scores, ids.contiguous(), None)
    )


def invoke(method, layer, dispatch, config, quant_info=None):
    with (
        patch.object(
            runner, "get_parallel", return_value=SimpleNamespace(tp_group=None)
        ),
        patch.object(runner, "is_allocation_symmetric", return_value=False),
        patch.object(runner, "use_symmetric_memory", return_value=nullcontext()),
    ):
        return runner.fused_experts_none_to_flashinfer_cutlass(
            dispatch, quant_info or method._flashinfer_quant_info(layer), config
        ).hidden_states


@pytest.mark.parametrize("tp_size,tp_rank", [(8, 3), (1, 0)])
@pytest.mark.parametrize(
    "backend", [MoeRunnerBackend.CUTLASS, MoeRunnerBackend.FLASHINFER_CUTLASS]
)
def test_real_gate_up_loader(tp_size, tp_rank, backend):
    # FlashInfer loads up_proj first; the native kernel keeps gate first.
    method, _, _ = new_adapter(backend, 1, 0, 256, 256, 1)
    config = MoeRunnerConfig(is_gated=True)
    for dtype in (torch.int8, torch.float32):
        layer = SimpleNamespace(
            moe_runner_config=config,
            quant_method=method,
            moe_tp_size=tp_size,
            moe_tp_rank=tp_rank,
            use_padded_loading=False,
            use_presharded_weights=False,
            use_triton_kernels=False,
        )
        out = torch.zeros(8, 16, device="cuda", dtype=dtype)
        gate = (
            torch.arange(4 * tp_size, device="cuda")
            .to(dtype)
            .view(-1, 1)
            .expand(-1, 16)
        )
        up = gate + 64
        for shard, values in (("w1", gate), ("w3", up)):
            FusedMoE._load_w13(layer, out, 0, shard, values)
        first, second = (up, gate) if method.use_flashinfer else (gate, up)
        torch.testing.assert_close(out[:4], first[tp_rank * 4 : (tp_rank + 1) * 4])
        torch.testing.assert_close(out[4:], second[tp_rank * 4 : (tp_rank + 1) * 4])


def test_payload_and_fail_fast():
    methods, _, config = make_layer(8, 3)
    method, layer = methods[1]
    q = method._flashinfer_quant_info(layer)
    assert len(q.quant_scales) == 8
    # Every non-empty tensor is a registered parameter, so presharded loads
    # restore it and CPU offload stages it.
    params = dict(layer.named_parameters())
    for index, name in enumerate(
        (
            "w13_weight_scale_inv",
            "w2_weight_scale_inv",
            "w13_act_scale_inv",
            "w2_act_scale_inv",
        )
    ):
        assert q.quant_scales[index] is params[name]
    assert q.quant_scales[6] is params["w13_alpha"]
    assert q.quant_scales[7] is params["w2_alpha"]
    assert q.w13_weight is params["w13_weight"] and q.w2_weight is params["w2_weight"]
    # EPLB migrates per-expert tensors only; the derived scales are rank-wide.
    assert {
        name
        for name, param in layer.named_parameters()
        if filter_moe_weight_param_global_expert(name, param, 32)
    } == {"w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"}
    assert [t.numel() for t in q.quant_scales[2:]] == [6144, 2048, 0, 0, 32, 32]
    assert all(t.is_contiguous() for t in q.quant_scales)
    assert all(t.dtype == torch.bfloat16 for t in q.quant_scales[:6])
    assert all(t.dtype == torch.float32 for t in q.quant_scales[6:])
    for index, value in ((2, 1 / 0.75), (3, 1 / 1.25), (6, 0.75), (7, 1.25)):
        torch.testing.assert_close(
            q.quant_scales[index],
            torch.full_like(q.quant_scales[index], value),
            rtol=0,
            atol=0,
        )
    with (
        patch(
            "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
            return_value=MoeA2ABackend.FLASHINFER,
        ),
    ):
        with pytest.raises(ValueError, match="supports only --moe-a2a-backend none"):
            method._validate_flashinfer_config()
    for name, value in (
        ("activation", "gelu"),
        ("is_gated", False),
        ("apply_router_weight_on_input", True),
    ):
        bad_config = MoeRunnerConfig(**{name: value})
        with pytest.raises(ValueError, match="gated SiLU"):
            method.create_moe_runner(layer, bad_config)
    with patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)):
        with patch(
            "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
            return_value=MoeA2ABackend.NONE,
        ):
            with pytest.raises(ValueError, match="SM90"):
                method._validate_flashinfer_config()


@pytest.mark.parametrize("ep_size,ep_rank", [(1, 0), (8, 3)])
@pytest.mark.parametrize("finalize", [False, True])
def test_direct_flashinfer_and_empty_expert_replay(ep_size, ep_rank, finalize):
    """Separate adapter/replay correctness from cross-kernel rounding differences."""
    from flashinfer.fused_moe import (
        cutlass_fused_moe,
        interleave_moe_scales_for_sm90_mixed_gemm,
        interleave_moe_weights_for_sm90_mixed_gemm,
    )
    from flashinfer.fused_moe.core import ActivationType

    methods, raw, config = make_layer(ep_size, ep_rank)
    method, layer = methods[1]
    w1, w2, s1, s2, _, _ = raw
    packed1 = pack_int4_values_to_int8(torch.cat(w1.chunk(2, dim=1)[::-1], dim=1))
    packed2 = pack_int4_values_to_int8(w2)
    direct_w1 = interleave_moe_weights_for_sm90_mixed_gemm(
        packed1.view(torch.uint8), "int4"
    )
    direct_w2 = interleave_moe_weights_for_sm90_mixed_gemm(
        packed2.view(torch.uint8), "int4"
    )
    direct_s1 = interleave_moe_scales_for_sm90_mixed_gemm(
        torch.cat(s1.chunk(2, dim=1)[::-1], dim=1), 128
    )
    direct_s2 = interleave_moe_scales_for_sm90_mixed_gemm(s2, 128)
    q = method._flashinfer_quant_info(layer)
    torch.testing.assert_close(q.w13_weight, direct_w1, rtol=0, atol=0)
    torch.testing.assert_close(q.w2_weight, direct_w2, rtol=0, atol=0)
    scales = [direct_s1, direct_s2, *q.quant_scales[2:]]
    x = torch.randn(8, 6144, device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(8, device="cuda", dtype=torch.int32).expand(8, 8).contiguous()
    scores = torch.full((8, 8), 0.125, device="cuda")
    dispatch = StandardDispatchOutput(x, None, StandardTopKOutput(scores, ids, None))
    with patch.object(
        runner.envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE, "get", return_value=finalize
    ):
        for _ in range(3):
            invoke(method, layer, dispatch, config)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = invoke(method, layer, dispatch, config)
        for start in (0, 96, 128, 96, 0):
            ids.copy_(
                (torch.arange(8, device="cuda", dtype=torch.int32) + start).expand(8, 8)
            )
            x.normal_()
            output.fill_(float("nan"))
            graph.replay()
            direct = torch.full_like(x, float("nan"))
            cutlass_fused_moe(
                input=x,
                output=direct,
                token_selected_experts=ids,
                token_final_scales=scores,
                fc1_expert_weights=direct_w1,
                fc2_expert_weights=direct_w2,
                quant_scales=scales,
                output_dtype=torch.bfloat16,
                tp_size=layer.moe_tp_size,
                tp_rank=layer.moe_tp_rank,
                ep_size=ep_size,
                ep_rank=ep_rank,
                activation_type=ActivationType.Swiglu,
                use_w4_group_scaling=True,
                use_packed_weights=True,
                use_fused_finalize=finalize,
                tune_max_num_tokens=runner._cutlass_moe_tune_max_num_tokens(8),
            )
            direct.mul_(config.routed_scaling_factor)
            torch.testing.assert_close(output, direct, rtol=0, atol=0)
            if ep_size == 8 and start != 96:
                assert torch.count_nonzero(output).item() == 0


def test_empty_input_does_not_launch_kernel():
    methods, _, config = make_layer(8, 3)
    method, layer = methods[1]
    x = torch.empty(0, 6144, device="cuda", dtype=torch.bfloat16)
    ids = torch.empty(0, 8, device="cuda", dtype=torch.int32)
    scores = torch.empty(0, 8, device="cuda")
    dispatch = StandardDispatchOutput(x, None, StandardTopKOutput(scores, ids, None))
    with patch.object(runner, "_flashinfer_cutlass_fused_moe") as kernel:
        output = invoke(method, layer, dispatch, config)
    kernel.assert_not_called()
    assert output.shape == x.shape
    assert output.dtype == x.dtype


def test_presharded_warm_reload_restores_derived_scales():
    """Presharded loads post-process placeholders, then copy the dump in place."""
    methods, _, config = make_layer(8, 3)
    method, layer = methods[1]
    warm, warm_layer, _ = new_adapter(
        MoeRunnerBackend.FLASHINFER_CUTLASS, 8, 3, 6144, 2048, 32
    )
    warm.process_weights_after_loading(warm_layer)
    warm_state = warm_layer.state_dict()
    assert warm_state.keys() == layer.state_dict().keys()
    for name, tensor in layer.state_dict().items():
        warm_state[name].copy_(tensor)
    for got, want in zip(
        warm._flashinfer_quant_info(warm_layer).quant_scales,
        method._flashinfer_quant_info(layer).quant_scales,
    ):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    dispatch = make_dispatch()
    torch.testing.assert_close(
        invoke(warm, warm_layer, dispatch, config),
        invoke(method, layer, dispatch, config),
        rtol=0,
        atol=0,
    )


def test_cpu_offload_stages_packed_weights():
    methods, _, config = make_layer(8, 3)
    method, layer = methods[1]
    dispatch = make_dispatch()
    expected = invoke(method, layer, dispatch, config)
    layer.forward = lambda d: invoke(method, layer, d, config)
    OffloaderV1(cpu_offload_max_bytes=1 << 40).maybe_offload_to_cpu(layer)
    assert layer.w13_weight.device.type == "cpu"
    assert layer.w13_act_scale_inv.device.type == "cpu"
    torch.testing.assert_close(layer.forward(dispatch), expected, rtol=0, atol=0)


def test_routed_scaling_opt_out():
    methods, _, config = make_layer(8, 3)
    method, layer = methods[1]
    dispatch = make_dispatch()
    q = method._flashinfer_quant_info(layer)
    scaled = invoke(method, layer, dispatch, config)
    unscaled = invoke(
        method,
        layer,
        dispatch,
        config,
        dataclasses.replace(q, apply_routed_scaling_factor=False),
    )
    torch.testing.assert_close(
        unscaled.mul_(config.routed_scaling_factor), scaled, rtol=0, atol=0
    )


def test_weight_updates_rejected_per_model():
    # The mark sits on the model whose layers were built with the config, so a
    # pipeline stage without MoE layers rejects too, and so does a draft that
    # builds from a copy (Hunyuan V4 NextN). A draft that registers the target's
    # lm_head (DSpark) does not, nor does one that builds its layers without the
    # config (LongCat NextN with `mtp` in `disable_quant_module`).
    class Stage(torch.nn.Module):
        def __init__(self, config, quant_config):
            super().__init__()
            quant_config = config.layer_config(quant_config)
            self.proj = torch.nn.Linear(4, 4)
            self.proj.quant_method = quant_config and W4AFp8MoEMethod(quant_config)
            self.lm_head = torch.nn.Linear(4, 4)

    def build(backend, layer_config=lambda quant_config: quant_config):
        with (
            patch.object(loader, "get_model_architecture", return_value=(Stage, "")),
            patch(
                "sglang.srt.layers.moe.utils.get_moe_runner_backend",
                return_value=backend,
            ),
        ):
            return loader._initialize_model(
                SimpleNamespace(hf_config=SimpleNamespace(layer_config=layer_config)),
                SimpleNamespace(draft_model_idx=None),
                W4AFp8Config(),
            )

    assert (
        _unsupported_derived_weight_cache_error(build(MoeRunnerBackend.CUTLASS)) is None
    )
    target = build(MoeRunnerBackend.FLASHINFER_CUTLASS)
    assert "FlashInfer W4AFP8" in _unsupported_derived_weight_cache_error(target)
    draft = torch.nn.Module()
    draft.lm_head = target.lm_head
    assert _unsupported_derived_weight_cache_error(draft) is None
    copied_draft = build(MoeRunnerBackend.FLASHINFER_CUTLASS, copy.deepcopy)
    assert "FlashInfer W4AFP8" in _unsupported_derived_weight_cache_error(copied_draft)
    unquantized_draft = build(MoeRunnerBackend.FLASHINFER_CUTLASS, lambda _: None)
    assert _unsupported_derived_weight_cache_error(unquantized_draft) is None


def test_single_local_expert_scales_stay_put():
    # With one local expert, (1,) scales match EPLB's per-expert filter.
    methods, _, _ = make_layer(8, 3, experts=8)
    _, layer = methods[1]
    assert {
        name
        for name, param in layer.named_parameters()
        if filter_moe_weight_param_global_expert(name, param, 1)
    } == {"w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"}
    for alpha, scale in (
        ("w13_alpha", "w13_input_scale"),
        ("w2_alpha", "w2_input_scale"),
    ):
        assert getattr(layer, alpha).data_ptr() != getattr(layer, scale).data_ptr()


def test_config_and_kt_fail_fast():
    # The parser keeps the declared size (Humming reads it); the W4AFP8 MoE
    # method rejects it for both runners.
    config = W4AFp8Config.from_config({"quant_method": "w4afp8", "group_size": 64})
    assert config.group_size == 64
    assert W4AFp8Config.from_config({"quant_method": "w4afp8"}).group_size == 128
    with pytest.raises(ValueError, match="group_size 128 only"):
        W4AFp8MoEMethod(config).create_weights(
            torch.nn.Module(),
            32,
            6144,
            2048,
            torch.bfloat16,
            weight_loader=lambda *a: None,
        )
    methods, _, _ = make_layer(8, 3)
    method, _ = methods[1]
    with (
        get_context().override_server_args(
            chunked_prefill_size=8192, kt_weight_path="/kt"
        ),
        patch(
            "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
            return_value=MoeA2ABackend.NONE,
        ),
    ):
        with pytest.raises(ValueError, match="KTransformers"):
            method._validate_flashinfer_config()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-x"]))
