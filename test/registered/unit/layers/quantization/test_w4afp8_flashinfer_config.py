"""CPU checks for the FlashInfer W4AFP8 MoE config, loader and update guards.

The kernel checks live in test/registered/kernels/ops/moe/test_w4afp8_flashinfer.py.
"""

import copy
import sys
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization import w4afp8
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.w4afp8 import W4AFp8Config, W4AFp8MoEMethod
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _unsupported_derived_weight_cache_error,
)
from sglang.srt.model_loader import loader
from sglang.srt.model_loader.weight_utils import initialize_dummy_weights
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def new_adapter(
    backend=MoeRunnerBackend.FLASHINFER_CUTLASS,
    config=None,
    a2a=MoeA2ABackend.NONE,
    capability=(9, 0),
    **server_args,
):
    """Create an adapter's CPU weights, as if on SM90 with FlashInfer installed."""
    method = W4AFp8MoEMethod(config or W4AFp8Config())
    layer = torch.nn.Module()
    with ExitStack() as stack:
        stack.enter_context(
            get_context().override_server_args(chunked_prefill_size=8192, **server_args)
        )
        for target, value in (
            ("sglang.srt.layers.moe.utils.get_moe_runner_backend", backend),
            ("sglang.srt.layers.moe.utils.get_moe_a2a_backend", a2a),
            ("torch.cuda.is_available", True),
            ("torch.cuda.get_device_capability", capability),
        ):
            stack.enter_context(patch(target, return_value=value))
        stack.enter_context(patch.object(w4afp8, "_check_flashinfer_w4afp8_api"))
        method.create_weights(
            layer, 1, 256, 256, torch.bfloat16, weight_loader=lambda *a: None
        )
    return method, layer


@pytest.mark.parametrize("tp_size,tp_rank", [(8, 3), (1, 0)])
@pytest.mark.parametrize(
    "backend", [MoeRunnerBackend.CUTLASS, MoeRunnerBackend.FLASHINFER_CUTLASS]
)
def test_real_gate_up_loader(tp_size, tp_rank, backend):
    # FlashInfer loads up_proj first; the native kernel keeps gate first.
    method, _ = new_adapter(backend)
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
        out = torch.zeros(8, 16, dtype=dtype)
        gate = torch.arange(4 * tp_size).to(dtype).view(-1, 1).expand(-1, 16)
        up = gate + 64
        for shard, values in (("w1", gate), ("w3", up)):
            FusedMoE._load_w13(layer, out, 0, shard, values)
        first, second = (up, gate) if method.use_flashinfer else (gate, up)
        rows = slice(tp_rank * 4, (tp_rank + 1) * 4)
        torch.testing.assert_close(out[:4], first[rows])
        torch.testing.assert_close(out[4:], second[rows])


@pytest.mark.parametrize(
    "env,error",
    [
        ({"a2a": MoeA2ABackend.FLASHINFER}, "supports only --moe-a2a-backend none"),
        ({"capability": (10, 0)}, "SM90"),
        ({"kt_weight_path": "/kt"}, "KTransformers"),
        ({"dwdp_size": 2}, "DWDP"),
        ({"offload_group_size": 1}, "--offload-group-size"),
    ],
)
def test_unsupported_setups_fail_fast(env, error):
    with pytest.raises(ValueError, match=error):
        new_adapter(**env)


def test_config_fail_fast():
    # The parser keeps the declared size (Humming reads it); the W4AFP8 MoE
    # method rejects it for both runners.
    config = W4AFp8Config.from_config({"quant_method": "w4afp8", "group_size": 64})
    assert config.group_size == 64
    assert W4AFp8Config.from_config({"quant_method": "w4afp8"}).group_size == 128
    with pytest.raises(ValueError, match="group_size 128 only"):
        new_adapter(config=config)
    method, layer = new_adapter()
    for name, value in (
        ("activation", "gelu"),
        ("is_gated", False),
        ("apply_router_weight_on_input", True),
    ):
        with pytest.raises(ValueError, match="gated SiLU"):
            method.create_moe_runner(layer, MoeRunnerConfig(**{name: value}))


@pytest.mark.parametrize("scale", [0.0, float("inf"), 1e-40])
def test_bad_activation_scale_fails_before_repacking(scale):
    # 1e-40 is a positive FP32 subnormal whose BF16 reciprocal is inf.
    method, layer = new_adapter()
    layer.w13_input_scale.data.fill_(1.0)
    layer.w2_input_scale.data.fill_(scale)
    weight = layer.w13_weight
    with pytest.raises(ValueError, match="activation scales"):
        method.process_weights_after_loading(layer)
    assert layer.w13_weight is weight


def test_dummy_load_gives_unit_activation_scales():
    _, layer = new_adapter()
    initialize_dummy_weights(layer)
    for name in ("w13_input_scale", "w2_input_scale"):
        assert torch.equal(getattr(layer, name), torch.ones_like(getattr(layer, name)))


def test_weight_updates_rejected_per_model():
    # The mark sits on the model whose layers were built with the config, so a
    # pipeline stage without MoE layers rejects too, and so does a draft that
    # builds from a copy (Hunyuan V4 NextN). A draft that registers the
    # target's lm_head (DSpark) does not, nor does one that builds its layers
    # without the config (LongCat NextN with `mtp` in `disable_quant_module`).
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

    native = build(MoeRunnerBackend.CUTLASS)
    assert _unsupported_derived_weight_cache_error(native) is None
    target = build(MoeRunnerBackend.FLASHINFER_CUTLASS)
    assert "FlashInfer W4AFP8" in _unsupported_derived_weight_cache_error(target)
    draft = torch.nn.Module()
    draft.lm_head = target.lm_head
    assert _unsupported_derived_weight_cache_error(draft) is None
    copied_draft = build(MoeRunnerBackend.FLASHINFER_CUTLASS, copy.deepcopy)
    assert "FlashInfer W4AFP8" in _unsupported_derived_weight_cache_error(copied_draft)
    unquantized_draft = build(MoeRunnerBackend.FLASHINFER_CUTLASS, lambda _: None)
    assert _unsupported_derived_weight_cache_error(unquantized_draft) is None


@pytest.mark.parametrize(
    "backend, rejects",
    [(MoeRunnerBackend.FLASHINFER_CUTLASS, True), (MoeRunnerBackend.CUTLASS, False)],
)
def test_weight_updates_rejected_when_stage_is_ignored(backend, rejects):
    # Every projection of a dense pipeline stage may be in `ignored_layers`; the
    # stage must still reject along with the MoE stages.
    class DenseStage(torch.nn.Module):
        def __init__(self, config, quant_config):
            super().__init__()
            self.proj = ReplicatedLinear(
                128,
                128,
                quant_config=quant_config,
                prefix="model.layers.0.mlp.down_proj",
            )

    config = W4AFp8Config.from_config(
        {"quant_method": "w4afp8", "ignored_layers": ["model.layers.0"]}
    )
    with (
        patch.object(loader, "get_model_architecture", return_value=(DenseStage, "")),
        patch(
            "sglang.srt.layers.moe.utils.get_moe_runner_backend", return_value=backend
        ),
    ):
        stage = loader._initialize_model(
            SimpleNamespace(hf_config=SimpleNamespace()),
            SimpleNamespace(draft_model_idx=None),
            config,
        )
    assert isinstance(stage.proj.quant_method, UnquantizedLinearMethod)
    assert (_unsupported_derived_weight_cache_error(stage) is not None) == rejects


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
