from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.runtime.layers import linear
from sglang.multimodal_gen.runtime.layers.mlp import MLP
from sglang.multimodal_gen.runtime.models.dits.mova_video_dit import (
    initialize_mova_transformer_layers,
)
from sglang.multimodal_gen.runtime.utils.quantization_utils import (
    process_model_weights_after_loading,
)


@pytest.mark.parametrize("use_cpu_amx_weight_packing", [False, True])
def test_unquantized_linear_cpu_amx_weight_packing_opt_out(
    monkeypatch, use_cpu_amx_weight_packing
):
    monkeypatch.setattr(linear, "USE_CPU_AMX", True)
    monkeypatch.setattr(
        linear, "get_tp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0)
    )
    calls = []
    monkeypatch.setattr(
        linear,
        "_amx_process_weight_after_loading",
        lambda layer, names: calls.append((layer, names)),
    )
    layers = [
        linear.ReplicatedLinear(
            32, 32, use_cpu_amx_weight_packing=use_cpu_amx_weight_packing
        ),
        linear.MergedReplicatedLinear(
            32, [16, 16], use_cpu_amx_weight_packing=use_cpu_amx_weight_packing
        ),
        linear.ColumnParallelLinear(
            32, 32, use_cpu_amx_weight_packing=use_cpu_amx_weight_packing
        ),
        linear.MergedColumnParallelLinear(
            32, [16, 16], use_cpu_amx_weight_packing=use_cpu_amx_weight_packing
        ),
        linear.QKVParallelLinear(
            32, 16, 2, use_cpu_amx_weight_packing=use_cpu_amx_weight_packing
        ),
        linear.RowParallelLinear(
            32, 32, use_cpu_amx_weight_packing=use_cpu_amx_weight_packing
        ),
    ]
    mlp = MLP(
        32, 32, output_dim=32, use_cpu_amx_weight_packing=use_cpu_amx_weight_packing
    )
    layers.extend([mlp.fc_in, mlp.fc_out])

    for layer in layers:
        assert layer.use_cpu_amx_weight_packing is use_cpu_amx_weight_packing
        layer.quant_method.process_weights_after_loading(layer)

    expected = (
        [(layer, ["weight"]) for layer in layers] if use_cpu_amx_weight_packing else []
    )
    assert calls == expected


def test_unquantized_linear_cpu_amx_weight_packing_defaults_true(monkeypatch):
    monkeypatch.setattr(linear, "USE_CPU_AMX", True)
    calls = []
    monkeypatch.setattr(
        linear,
        "_amx_process_weight_after_loading",
        lambda layer, names: calls.append((layer, names)),
    )
    layer = linear.LinearBase(32, 32)
    assert layer.use_cpu_amx_weight_packing is True
    layer.quant_method.process_weights_after_loading(layer)
    assert calls == [(layer, ["weight"])]


def test_unquantized_linear_cpu_amx_weight_packing_requires_attribute(monkeypatch):
    monkeypatch.setattr(linear, "USE_CPU_AMX", True)
    with pytest.raises(AttributeError, match="use_cpu_amx_weight_packing"):
        linear.UnquantizedLinearMethod().process_weights_after_loading(
            torch.nn.Module()
        )


def test_mova_only_disables_cpu_time_projection_packing(monkeypatch):
    monkeypatch.setattr(linear, "USE_CPU_AMX", True)
    monkeypatch.setattr(
        linear, "get_tp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0)
    )
    packed_layers = []
    monkeypatch.setattr(
        linear,
        "_amx_process_weight_after_loading",
        lambda layer, names: packed_layers.append((layer, names)),
    )
    model = torch.nn.Module()
    config = SimpleNamespace(text_dim=32, freq_dim=32, dim=32, num_layers=0)
    initialize_mova_transformer_layers(model, config, None)

    for module in (model.time_embedding, model.time_projection):
        for layer in module.modules():
            if isinstance(layer, linear.LinearBase):
                assert layer.use_cpu_amx_weight_packing is False
    assert model.text_embedding.fc_in.use_cpu_amx_weight_packing is True
    assert model.text_embedding.fc_out.use_cpu_amx_weight_packing is True

    process_model_weights_after_loading(model)
    assert packed_layers == [
        (model.text_embedding.fc_in, ["weight"]),
        (model.text_embedding.fc_out, ["weight"]),
    ]
