# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 transformer checkpoints in the rowwise FP8 format.

The checkpoint holds what the online ``--quantization fp8`` path makes of each
FP8 linear (an ``F8_E4M3 [N, K]`` weight and an ``F32 [N]`` per-row scale) and
the BF16 checkpoint's other tensors. Loading it must give the online path's
parameters byte for byte, with no BF16 copy and no requantization, and refuse
anything else loudly.

The CPU tests stand in for the two CUDA pieces of the online path: CUTLASS
support (which selects the per-row branch) and ``per_token_group_quant_fp8`` (a
torch copy of its math; the file holds whatever bytes the real kernel made). The
CUDA test runs the real kernels and GEMM.
"""

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MiniMaxH3DiTArchConfig,
    MiniMaxH3DiTConfig,
)
from sglang.multimodal_gen.runtime.layers.linear import ColumnParallelLinear
from sglang.multimodal_gen.runtime.layers.lora.linear import wrap_with_lora_layer
from sglang.multimodal_gen.runtime.layers.quantization import fp8 as fp8_module
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import (
    Fp8Config,
    Fp8LinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.rowwise_fp8 import (
    FP8_FORMAT,
    RowwiseFp8Config,
    RowwiseFp8Error,
)
from sglang.multimodal_gen.runtime.loader import fsdp_load
from sglang.multimodal_gen.runtime.loader.minimax_h3_weights import (
    inspect_minimax_h3_safetensors,
    resolve_minimax_h3_checkpoint_quantization,
    verify_minimax_h3_checkpoint_quantization,
)
from sglang.multimodal_gen.runtime.loader.transformer_load_utils import (
    resolve_transformer_quant_load_spec,
)
from sglang.multimodal_gen.runtime.loader.weight_load_plan import WeightLoadPlan
from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import MiniMaxH3DiTModel
from sglang.multimodal_gen.runtime.models.parameter import ChannelQuantScaleParameter

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")

CPU = torch.device("cpu")


def _arch(**overrides) -> MiniMaxH3DiTArchConfig:
    # Two heads of 12: the 72 fused qkv rows are grouped per head in the BF16
    # checkpoint, so the native/grouped distinction is real.
    return MiniMaxH3DiTArchConfig(
        num_layers=2,
        token_refiner_num_layers=1,
        hidden_size=16,
        num_attention_heads=2,
        attention_head_dim=12,
        ffn_hidden_size=32,
        latents_dim=2,
        audio_latents_dim=4,
        patch_size=(1, 1, 1),
        text_dim=8,
        timestep_input_dim=8,
        time_embed_hidden_size=16,
        time_embed_dim=8,
        adaln_out_features=18 * 16,
        final_adaln_out_features=2 * 16,
        rope_inv_freq_len=2,
        **overrides,
    )


def _per_row_quant(x: torch.Tensor, group_size: int, eps: float = 1e-10, **_):
    """per_token_group_quant_fp8 with one group per row, in torch: [N, K] -> FP8
    [N, K] and a float32 [N, 1] scale, as the kernel returns them."""
    assert group_size == x.shape[-1] and x.is_contiguous()
    finfo = torch.finfo(torch.float8_e4m3fn)
    rows = x.float()
    scale = rows.abs().amax(dim=-1, keepdim=True).clamp(min=eps) / finfo.max
    quantized = (rows * (1.0 / scale)).clamp(finfo.min, finfo.max)
    return quantized.to(torch.float8_e4m3fn), scale


@contextmanager
def _cutlass_gpu():
    """What Fp8LinearMethod sees on an SM89+ CUDA GPU, on the CPU."""
    with (
        patch.object(fp8_module, "cutlass_fp8_supported", return_value=True),
        patch.object(fp8_module, "can_auto_enable_marlin_fp8", return_value=False),
        patch.object(fp8_module, "is_gfx1250_supported", return_value=False),
        patch.object(fp8_module, "per_token_group_quant_fp8", _per_row_quant),
    ):
        yield


def _load(arch, quant_config, files: list[Path]) -> MiniMaxH3DiTModel:
    """The transformer loader's own path: mapped names, the QKV loaders,
    process_weights_after_loading and H3's post-load checks."""
    with (
        _cutlass_gpu(),
        # A discrete-GPU host: no host spill of the fused tensors.
        patch.object(fsdp_load, "host_copies_are_redundant", return_value=False),
    ):
        return fsdp_load.maybe_load_fsdp_model(
            model_cls=MiniMaxH3DiTModel,
            init_params={
                "config": MiniMaxH3DiTConfig(arch_config=arch),
                "hf_config": {},
                "quant_config": quant_config,
            },
            weight_dir_list=[str(path) for path in files],
            device=CPU,
            hsdp_replicate_dim=1,
            hsdp_shard_dim=1,
            param_dtype=None,
            reduce_dtype=torch.float32,
            strict=False,
            weight_load_plan=WeightLoadPlan(checkpoint_load_device=CPU),
        )


def _bf16_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    """A native-layout H3 checkpoint: runtime names, qkv rows grouped per head."""
    with torch.device("meta"):
        model = MiniMaxH3DiTModel(
            config=MiniMaxH3DiTConfig(arch_config=_arch()),
            hf_config={},
            quant_config=None,
        )
    generator = torch.Generator().manual_seed(0)
    tensors = {}
    for name, meta in model.state_dict().items():
        value = torch.randn(meta.shape, generator=generator)
        if value.dim() == 2:  # distinct row ranges: a misplaced scale cannot hide
            value *= torch.linspace(0.01, 1.0, value.shape[0]).unsqueeze(1)
        tensors[name] = value.to(meta.dtype)
    save_file(tensors, str(path), metadata={"format": "pt"})
    return tensors


def _fp8_layers(model: nn.Module) -> dict[str, nn.Module]:
    return {
        module.prefix: module
        for module in model.modules()
        if isinstance(getattr(module, "quant_method", None), Fp8LinearMethod)
    }


def _declaration(prefixes, *, formats=None, **overrides) -> dict:
    layers = {prefix: {"format": FP8_FORMAT} for prefix in sorted(prefixes)}
    layers.update({prefix: {"format": f} for prefix, f in (formats or {}).items()})
    return {
        "format_version": "1.1",
        "layers": layers,
        "quant_configs": {FP8_FORMAT: {"scale_recipe": "rowwise"}},
        **overrides,
    }


def _save(path: Path, tensors: dict, declaration: dict | None) -> Path:
    metadata = {"format": "pt"}
    if declaration is not None:
        metadata["_quantization_metadata"] = json.dumps(declaration)
    save_file(tensors, str(path), metadata=metadata)
    return path


def _export(online: nn.Module, bf16: dict, path: Path) -> Path:
    """A rowwise FP8 checkpoint exported from the online layers: each FP8
    layer's weight as [N, K] in SGLang's [q; k; v] row order, its scale as [N],
    and every other tensor of the BF16 checkpoint unchanged."""
    tensors = dict(bf16)
    layers = _fp8_layers(online)
    for prefix, layer in layers.items():
        tensors[f"{prefix}.weight"] = layer.weight.detach().t().contiguous()
        tensors[f"{prefix}.weight_scale"] = layer.weight_scale.detach().reshape(-1)
    return _save(path, tensors, _declaration(layers))


def _resolve(files: list[Path]) -> RowwiseFp8Config:
    paths = [str(path) for path in files]
    _, markers = inspect_minimax_h3_safetensors(paths)
    return resolve_minimax_h3_checkpoint_quantization(markers, paths)


def _records(model: nn.Module) -> dict[tuple[str, str], torch.Tensor]:
    records = {("param", n): p for n, p in model.named_parameters()}
    records.update({("buffer", n): b for n, b in model.named_buffers()})
    return records


def _bytes(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().reshape(-1).contiguous().view(torch.uint8)


def _assert_same_model(online: nn.Module, loaded: nn.Module) -> None:
    """Every parameter and buffer: same type, dtype, shape, stride and bytes."""
    first, second = _records(online), _records(loaded)
    assert first.keys() == second.keys()
    for key, a in first.items():
        b = second[key]
        assert type(a) is type(b), key
        assert (a.dtype, a.shape, a.stride()) == (b.dtype, b.shape, b.stride()), key
        assert torch.equal(_bytes(a), _bytes(b)), key


def _assert_same_fp8_path(online: nn.Module, loaded: nn.Module) -> None:
    first, second = _fp8_layers(online), _fp8_layers(loaded)
    assert first.keys() == second.keys() and first
    for prefix, layer in second.items():
        online_method, method = first[prefix].quant_method, layer.quant_method
        assert not online_method.per_channel_serialized
        assert method.per_channel_serialized
        for flag in ("cutlass_fp8_supported", "use_marlin", "block_quant"):
            assert getattr(method, flag) == getattr(online_method, flag), flag
        assert method.cutlass_fp8_supported and not method.use_marlin
        out_features = layer.weight.shape[1]
        assert tuple(layer.weight_scale.shape) == (1, out_features)
        assert layer.weight.t().is_contiguous()  # [K, N] view of [N, K] storage
        assert layer.input_scale is None and first[prefix].input_scale is None


@pytest.fixture
def online(tmp_path, single_process_model_parallel):
    """--quantization fp8 over the BF16 checkpoint."""
    bf16_path = tmp_path / "bf16.safetensors"
    bf16 = _bf16_checkpoint(bf16_path)
    return bf16, _load(_arch(), Fp8Config(), [bf16_path])


def test_online_quant_export_load_round_trip_is_byte_identical(online, tmp_path):
    bf16, online_model = online
    path = _export(online_model, bf16, tmp_path / "transformer-fl2va-fp8.safetensors")
    config = _resolve([path])

    assert isinstance(config, RowwiseFp8Config) and config.online_fp8_layout
    assert config.fp8_layers == set(_fp8_layers(online_model))
    loaded = _load(_arch(checkpoint_qkv_layout="native"), config, [path])
    verify_minimax_h3_checkpoint_quantization(loaded, config)

    _assert_same_model(online_model, loaded)
    _assert_same_fp8_path(online_model, loaded)
    for prefix, layer in _fp8_layers(loaded).items():
        assert type(layer.weight) is nn.Parameter, prefix
        assert type(layer.weight_scale) is nn.Parameter, prefix


def test_grouped_qkv_file_loads_into_the_same_parameters(online, tmp_path):
    """An offline per-row quantizer working on the BF16 file as stored leaves the
    qkv rows grouped per head. Without checkpoint_qkv_layout=native the loader
    permutes those FP8 rows, and must permute their [N] scales the same way."""
    bf16, online_model = online
    layers = _fp8_layers(online_model)
    tensors = dict(bf16)
    for prefix in layers:
        rows = bf16[f"{prefix}.weight"].contiguous()
        weight, scale = _per_row_quant(rows, rows.shape[-1])
        tensors[f"{prefix}.weight"] = weight
        tensors[f"{prefix}.weight_scale"] = scale.reshape(-1)
    path = _save(tmp_path / "grouped.safetensors", tensors, _declaration(layers))

    loaded = _load(_arch(), _resolve([path]), [path])

    _assert_same_model(online_model, loaded)
    in_file = tensors["blocks.0.attn.qkv_proj.weight_scale"]
    held = loaded.blocks[0].attn.qkv_proj.weight_scale.reshape(-1)
    assert not torch.equal(in_file, held)  # the scale moved with its rows


def test_shards_declaring_their_own_layers_load_the_same(online, tmp_path):
    bf16, online_model = online
    whole = _export(online_model, bf16, tmp_path / "whole.safetensors")
    first, second = {}, {}
    for name, tensor in load_file(str(whole)).items():
        (first if name.startswith("blocks.0.") else second)[name] = tensor
    shards = []
    for index, tensors in enumerate((first, second)):
        prefixes = {
            name.removesuffix(".weight_scale")
            for name in tensors
            if name.endswith(".weight_scale")
        }
        shards.append(
            _save(
                tmp_path / f"shard-{index}.safetensors", tensors, _declaration(prefixes)
            )
        )

    config = _resolve(shards)
    assert config.fp8_layers == _resolve([whole]).fp8_layers
    loaded = _load(_arch(checkpoint_qkv_layout="native"), config, shards)
    _assert_same_model(online_model, loaded)


def test_runtime_lora_takes_the_online_dynamic_path(online, tmp_path):
    bf16, online_model = online
    path = _export(online_model, bf16, tmp_path / "lora.safetensors")
    loaded = _load(_arch(checkpoint_qkv_layout="native"), _resolve([path]), [path])
    first, second = _fp8_layers(online_model), _fp8_layers(loaded)
    for prefix in ("blocks.0.attn.qkv_proj", "blocks.1.mlp.fc2"):
        a = wrap_with_lora_layer(first[prefix], lora_rank=4, lora_alpha=4)
        b = wrap_with_lora_layer(second[prefix], lora_rank=4, lora_alpha=4)
        assert type(a) is type(b)
        # FP8 bases are never merged into: --lora-path runs as dynamic LoRA.
        assert not a.can_merge_base_weight and not b.can_merge_base_weight
        assert a.weight.stride() == b.weight.stride()
        assert torch.equal(_bytes(a.weight), _bytes(b.weight))
        rows, columns = second[prefix].weight.shape[1], second[prefix].weight.shape[0]
        b.set_lora_weights(
            torch.zeros(4, columns, dtype=torch.bfloat16),
            torch.zeros(rows, 4, dtype=torch.bfloat16),
            merge_weights=False,
        )
        assert not b.merged and not b.disable_lora


def test_load_spec_takes_the_file_without_online_quantization(online, tmp_path):
    bf16, online_model = online
    path = _export(online_model, bf16, tmp_path / "spec.safetensors")
    config = _resolve([path])

    def server_args(**overrides):
        values = dict(
            transformer_weights_path=str(path),
            pipeline_config=SimpleNamespace(dit_precision="bf16"),
            nunchaku_config=None,
            quantization=None,
            quantization_ignored_layers=None,
            tp_size=1,
            dit_cpu_offload=False,
            direct_gpu_weight_loading=False,
            text_encoder_cpu_offload=False,
        )
        return SimpleNamespace(**{**values, **overrides})

    spec = resolve_transformer_quant_load_spec(
        hf_config={},
        server_args=server_args(),
        safetensors_list=[str(path)],
        component_model_path=str(tmp_path),
        model_cls=MiniMaxH3DiTModel,
        cls_name="MiniMaxH3DiTModel",
        checkpoint_quant_config=config,
    )
    assert spec.quant_config is config and spec.param_dtype is None
    assert not spec.needs_device_weight_postprocess  # no on-device quantization pass
    assert not spec.uses_comfy_layer_markers

    with pytest.raises(ValueError, match="do not also set --quantization"):
        resolve_transformer_quant_load_spec(
            hf_config={},
            server_args=server_args(quantization="fp8"),
            safetensors_list=[str(path)],
            component_model_path=str(tmp_path),
            model_cls=MiniMaxH3DiTModel,
            cls_name="MiniMaxH3DiTModel",
            checkpoint_quant_config=config,
        )


# ------------------------------------------------------------------ refusals
FC1, FC2 = "blocks.0.mlp.fc1", "blocks.0.mlp.fc2"


def _layer(dtype=torch.float8_e4m3fn, rows=8, columns=16) -> torch.Tensor:
    return torch.ones(rows, columns).to(dtype)


def _fc1(**tensors) -> dict[str, torch.Tensor]:
    """A valid rowwise fc1 with some of its tensors replaced (None: removed)."""
    layer = {"weight": _layer(), "weight_scale": torch.ones(8), **tensors}
    return {
        f"{FC1}.{name}": value for name, value in layer.items() if value is not None
    }


def _refused(tmp_path, tensors, declaration, error, match):
    path = _save(tmp_path / "bad.safetensors", tensors, declaration)
    with pytest.raises(error, match=match):
        _resolve([path])


@pytest.mark.parametrize(
    "tensors, declaration, match",
    [
        # the online path's [1, N] scale is not the file format, nor is [N, 1]
        (_fc1(weight_scale=torch.ones(1, 8)), _declaration({FC1}), r"shape \[8\]"),
        (_fc1(weight_scale=torch.ones(8, 1)), _declaration({FC1}), r"shape \[8\]"),
        (_fc1(weight_scale=torch.ones(8).half()), _declaration({FC1}), "dtype F32"),
        (_fc1(weight=_layer(torch.bfloat16)), _declaration({FC1}), "dtype F8_E4M3"),
        (_fc1(weight_scale=None), _declaration({FC1}), "missing weight_scale"),
        (_fc1(), _declaration({FC1}, format_version="1.0"), "format_version"),
        (
            _fc1(),
            _declaration({FC1}, quant_configs={FP8_FORMAT: {"scale_recipe": "x"}}),
            "scale_recipe",
        ),
        # FP8 bytes under a bf16 declaration would be dequantized on load
        (
            {**_fc1(), f"{FC2}.weight": _layer()},
            _declaration({FC1}, formats={FC2: "bf16"}),
            "not declared",
        ),
        (
            {**_fc1(), f"{FC2}.weight_scale": torch.ones(8)},
            _declaration({FC1}),
            "non-FP8 layer",
        ),
    ],
)
def test_contract_violations_are_refused(tmp_path, tensors, declaration, match):
    _refused(tmp_path, tensors, declaration, RowwiseFp8Error, match)


def test_rowwise_does_not_mix_with_comfy_formats(tmp_path):
    tensors = {
        **_fc1(),
        f"{FC2}.weight": _layer(),
        f"{FC2}.weight_scale": torch.ones(()),
    }
    _refused(
        tmp_path,
        tensors,
        _declaration({FC1}, formats={FC2: "float8_e4m3fn"}),
        NotImplementedError,
        r"cannot also carry Comfy quantization format\(s\): float8_e4m3fn$",
    )


def test_unrecognised_formats_stay_unsupported(tmp_path):
    _refused(
        tmp_path,
        _fc1(),
        _declaration((), formats={FC1: "rowwise-float8_e5m2"}),
        NotImplementedError,
        "Unsupported Comfy quantization format.*rowwise-float8_e5m2",
    )


def test_rowwise_needs_the_checkpoint_files():
    with pytest.raises(ValueError, match="requires checkpoint files"):
        resolve_minimax_h3_checkpoint_quantization({FC1: {"format": FP8_FORMAT}})


def test_shards_must_agree(tmp_path):
    first = _save(tmp_path / "a.safetensors", _fc1(), _declaration({FC1}))
    second = _save(
        tmp_path / "b.safetensors",
        {f"{FC2}.weight": _layer(), f"{FC2}.weight_scale": torch.ones(8)},
        _declaration({FC2}, format_version="1.0"),
    )
    with pytest.raises(RowwiseFp8Error, match="format_version"):
        _resolve([first, second])


def test_every_declared_layer_must_be_an_fp8_linear():
    # final_layer.video_out is built unquantized: its FP8 weight would be dequantized.
    config = RowwiseFp8Config(
        format_version="1.1",
        fp8_layers=frozenset({"blocks.0.attn.qkv_proj", "final_layer.video_out"}),
        online_fp8_layout=True,
    )
    with torch.device("meta"):
        model = MiniMaxH3DiTModel(
            config=MiniMaxH3DiTConfig(arch_config=_arch()),
            hf_config={},
            quant_config=config,
        )
    with pytest.raises(RowwiseFp8Error, match="final_layer.video_out"):
        verify_minimax_h3_checkpoint_quantization(model, config)
    config.fp8_layers = frozenset({"blocks.0.attn.qkv_proj"})
    verify_minimax_h3_checkpoint_quantization(model, config)


def test_online_layout_is_opt_in():
    """Other rowwise users (FLUX.3) keep the [N] scale parameter."""
    for online_layout, scale_shape, scale_type in (
        (False, (12,), ChannelQuantScaleParameter),
        (True, (1, 12), nn.Parameter),
    ):
        config = RowwiseFp8Config(
            format_version="1.1",
            fp8_layers=frozenset({"proj"}),
            online_fp8_layout=online_layout,
        )
        layer = ColumnParallelLinear(
            8, 12, bias=False, quant_config=config, prefix="proj"
        )
        layer.weight.weight_loader(layer.weight, _layer(rows=12, columns=8))
        layer.weight_scale.weight_loader(layer.weight_scale, torch.arange(12.0))
        layer.quant_method.process_weights_after_loading(layer)
        assert tuple(layer.weight.shape) == (8, 12)
        assert tuple(layer.weight_scale.shape) == scale_shape
        assert type(layer.weight_scale) is scale_type
        torch.testing.assert_close(layer.weight_scale.reshape(-1), torch.arange(12.0))


# ------------------------------------------------------------------ CUDA
def _fp8_cuda() -> bool:
    if not torch.cuda.is_available() or torch.version.hip:
        return False
    return torch.cuda.get_device_capability() >= (8, 9)


@pytest.mark.skipif(not _fp8_cuda(), reason="needs an FP8 CUDA GPU (SM89+)")
def test_cuda_loaded_layer_runs_the_online_gemm_bit_for_bit():
    """The real per-row quantization and GEMM: one FP8 linear quantized online,
    exported, loaded back: same bytes, same kernel, bit-identical outputs."""
    from sglang.srt.layers.quantization import fp8_utils

    torch.manual_seed(0)
    k, n = 512, 768
    bf16 = (torch.randn(n, k) * torch.linspace(0.01, 1.0, n).unsqueeze(1)).to(
        torch.bfloat16
    )
    with torch.device("cuda"):
        online = ColumnParallelLinear(
            k, n, bias=False, quant_config=Fp8Config(), prefix="proj"
        )
        online.weight.weight_loader(online.weight, bf16.cuda())
        online.quant_method.process_weights_after_loading(online)
        config = RowwiseFp8Config(
            format_version="1.1", fp8_layers=frozenset({"proj"}), online_fp8_layout=True
        )
        loaded = ColumnParallelLinear(
            k, n, bias=False, quant_config=config, prefix="proj"
        )
    loaded.weight.weight_loader(loaded.weight, online.weight.detach().t().contiguous())
    loaded.weight_scale.weight_loader(
        loaded.weight_scale, online.weight_scale.detach().reshape(-1)
    )
    loaded.quant_method.process_weights_after_loading(loaded)
    assert online.quant_method.cutlass_fp8_supported
    for name in ("weight", "weight_scale"):
        a, b = getattr(online, name), getattr(loaded, name)
        assert (a.dtype, a.shape, a.stride()) == (b.dtype, b.shape, b.stride())
        assert torch.equal(_bytes(a), _bytes(b))

    calls = []

    def spy(name):
        function = getattr(fp8_utils, name)

        def wrapped(*args, **kwargs):
            calls.append(name)
            return function(*args, **kwargs)

        return wrapped

    with (
        patch.object(fp8_utils, "fp8_scaled_mm", spy("fp8_scaled_mm")),
        patch.object(fp8_utils, "triton_scaled_mm", spy("triton_scaled_mm")),
    ):
        for m in (1, 17, 4096):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            calls.clear()
            first = online.quant_method.apply(online, x)
            online_path = list(calls)
            calls.clear()
            second = loaded.quant_method.apply(loaded, x)
            assert calls == online_path and calls, m
            assert torch.equal(first, second), m
