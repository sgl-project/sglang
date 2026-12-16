from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from sglang.multimodal_gen.runtime.layers import linear
from sglang.multimodal_gen.runtime.models.dits.mova_video_dit import (
    initialize_mova_transformer_layers,
    sinusoidal_embedding_1d,
)
from sglang.multimodal_gen.runtime.utils.precision import temporary_modules_fp32_dtype
from sglang.multimodal_gen.runtime.utils.quantization_utils import (
    process_model_weights_after_loading,
)
from sglang.srt.utils import cpu_has_amx_support, use_intel_amx_backend


@pytest.mark.parametrize("use_cpu_amx", [False, True])
def test_unquantized_linear_cpu_amx_opt_out(monkeypatch, use_cpu_amx):
    monkeypatch.setattr(linear, "USE_CPU_AMX", True)
    calls = []
    monkeypatch.setattr(
        linear,
        "_amx_process_weight_after_loading",
        lambda layer, names: calls.append((layer, names)),
    )
    layer = torch.nn.Module()
    method = linear.UnquantizedLinearMethod()
    method.use_cpu_amx = use_cpu_amx
    method.process_weights_after_loading(layer)
    assert calls == ([(layer, ["weight"])] if use_cpu_amx else [])


def test_cpu_amx_default_is_inherited_without_super_init():
    class SpecializedLinearMethod(linear.UnquantizedLinearMethod):
        def __init__(self):
            self.specialized = True

    assert SpecializedLinearMethod().use_cpu_amx


@pytest.mark.parametrize("is_cpu", [False, True])
def test_mova_only_disables_cpu_time_projection_packing(monkeypatch, is_cpu):
    monkeypatch.setattr(
        linear, "get_tp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0)
    )
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.models.dits.mova_video_dit.current_platform.is_cpu",
        lambda: is_cpu,
    )
    model = torch.nn.Module()
    config = SimpleNamespace(text_dim=32, freq_dim=32, dim=32, num_layers=0)
    initialize_mova_transformer_layers(model, config, None)
    for module in (model.time_embedding, model.time_projection):
        for layer in module.modules():
            if isinstance(layer, linear.LinearBase):
                assert layer.quant_method.use_cpu_amx is not is_cpu
    assert model.text_embedding.fc_in.quant_method.use_cpu_amx
    assert model.text_embedding.fc_out.quant_method.use_cpu_amx


@pytest.mark.skipif(
    not linear.current_platform.is_cpu() or not cpu_has_amx_support(),
    reason="Requires a CPU with native AMX kernels",
)
@pytest.mark.parametrize("dim", [1536, 5120])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mova_time_embedding_preserves_fp32_reference_and_storage(
    monkeypatch, dim, dtype
):
    monkeypatch.setattr(
        linear, "get_tp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0)
    )
    model = torch.nn.Module()
    config = SimpleNamespace(text_dim=32, freq_dim=256, dim=dim, num_layers=0)
    with torch.device("meta"):
        initialize_mova_transformer_layers(model, config, None)
    model.to_empty(device="cpu").to(dtype)
    torch.manual_seed(67)
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(std=0.01)
    modules = [model.time_embedding, model.time_projection]
    originals = {name: param.data for name, param in model.named_parameters()}
    process_model_weights_after_loading(model)
    assert use_intel_amx_backend(model.text_embedding.fc_in)
    assert use_intel_amx_backend(model.text_embedding.fc_out)
    for _ in range(2):
        with temporary_modules_fp32_dtype(modules):
            x = sinusoidal_embedding_1d(256, torch.tensor([500.0, 1000.0]))
            embedding = model.time_embedding(x)
            reference = F.linear(
                F.silu(
                    F.linear(
                        x,
                        originals["time_embedding.fc_in.weight"].float(),
                        originals["time_embedding.fc_in.bias"].float(),
                    )
                ),
                originals["time_embedding.fc_out.weight"].float(),
                originals["time_embedding.fc_out.bias"].float(),
            )
            torch.testing.assert_close(embedding, reference, rtol=0, atol=0)
            projection, _ = model.time_projection(embedding)
            expected = F.linear(
                F.silu(reference),
                originals["time_projection.1.weight"].float(),
                originals["time_projection.1.bias"].float(),
            )
            torch.testing.assert_close(projection, expected, rtol=0, atol=0)
            assert projection.unflatten(1, (6, dim)).shape == (2, 6, dim)
            for module in modules:
                for layer in module.modules():
                    if isinstance(layer, linear.LinearBase):
                        assert not use_intel_amx_backend(layer)
        for module_name in ("time_embedding", "time_projection"):
            for name, param in getattr(model, module_name).named_parameters():
                original = originals[f"{module_name}.{name}"]
                assert param.dtype == dtype
                assert param.data_ptr() == original.data_ptr()
