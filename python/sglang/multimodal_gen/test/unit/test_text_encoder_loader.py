import copy
import json
import os
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import transformers
from safetensors.torch import save_file
from torch import nn

from sglang.multimodal_gen.configs.models.encoders.qwen3 import Qwen3TextConfig
from sglang.multimodal_gen.configs.models.encoders.t5 import T5Config
from sglang.multimodal_gen.runtime.distributed import get_tp_group
from sglang.multimodal_gen.runtime.layers.linear import (
    LinearBase,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.comfy.int8 import (
    ComfyInt8EmbeddingMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.comfy.nvfp4 import (
    ComfyFullPrecisionNvfp4LinearMethod,
    ComfyNvfp4Config,
    ComfyNvfp4LinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.convrot_int8_config import (
    ConvRotInt8Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.kitchen_w4a4_config import (
    KitchenW4A4Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.kitchen_w4a8_config import (
    KitchenW4A8Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8Config
from sglang.multimodal_gen.runtime.layers.quantization.gguf import GGUFConfig
from sglang.multimodal_gen.runtime.layers.quantization.mxfp8 import MXFP8Config
from sglang.multimodal_gen.runtime.layers.rotary_embedding import RotaryEmbedding
from sglang.multimodal_gen.runtime.layers.rotary_embedding.factory import _ROPE_DICT
from sglang.multimodal_gen.runtime.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from sglang.multimodal_gen.runtime.loader import weight_destinations
from sglang.multimodal_gen.runtime.loader.component_loaders import text_encoder_loader
from sglang.multimodal_gen.runtime.loader.component_loaders.component_loader import (
    ComponentCheckpointUnsupportedError,
    NativeComponentLoaderRequired,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.text_encoder_loader import (
    TextEncoderLoader,
    _configure_encoder_quantization,
    _get_encoder_quant_config,
    _require_quantized_encoder_layers,
    _resolve_and_configure_encoder_quantization,
)
from sglang.multimodal_gen.runtime.loader.gguf_weights import GGUFTensorMeta
from sglang.multimodal_gen.runtime.loader.quantization import (
    inspect_comfy_quant_markers,
    process_model_weights_after_loading,
)
from sglang.multimodal_gen.runtime.loader.weight_destinations import (
    ReadInPlace,
    plan_load,
)
from sglang.multimodal_gen.runtime.loader.weight_readers import parallel_safetensors
from sglang.multimodal_gen.runtime.loader.weight_utils import (
    checkpoint_weights_iterator,
)
from sglang.multimodal_gen.runtime.models.encoders.base import (
    EncoderTensorParallelMixin,
    TextEncoder,
)
from sglang.multimodal_gen.runtime.models.encoders.gemma_3 import (
    Gemma3ForConditionalGeneration,
)
from sglang.multimodal_gen.runtime.models.encoders.minimax_h3_qwen3vl import (
    MiniMaxH3ConditioningProjection,
    MiniMaxH3Qwen3VLEncoder,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.srt.layers.linear import LinearBase as SrtLinearBase


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "starts_on_cpu,direct_gpu,parallel_reader,tp_size",
    [
        (False, False, False, 1),
        (True, False, False, 1),
        (False, True, False, 1),
        (False, True, True, 1),
        (False, True, True, 2),
        (False, False, None, 1),
        (False, False, None, 2),
    ],
)
def test_encoder_load_copies_checkpoint_into_final_parameters(
    tmp_path,
    monkeypatch,
    single_process_model_parallel,
    starts_on_cpu,
    direct_gpu,
    parallel_reader,
    tp_size,
):
    """GPU-resident encoders must not stage a second full GPU weight tensor;
    a direct GPU load reads the checkpoint on the device and fills the same
    parameters, which the parallel reader writes in place, also those of a split
    encoder. Without any option, a load that costs no extra memory picks the parallel
    reader, and only a weight that the encoder changes goes through the host. The
    weights may be in several folders."""
    automatic = parallel_reader is None
    changed_weight = "encoder.final_layer_norm.weight"

    def plan_all_but_one_weight(*args):
        load = plan_load(*args)
        name = changed_weight.removeprefix("encoder.")
        if load.parts.pop(name, None):
            load.others.add(name)
        return load

    monkeypatch.setattr(parallel_safetensors, "BOOKKEEPING_BYTES", -(64 << 20))
    if automatic:
        monkeypatch.delenv("SGLANG_DIFFUSION_PARALLEL_SAFETENSORS", raising=False)
        monkeypatch.setattr(weight_destinations, "plan_load", plan_all_but_one_weight)
    else:
        monkeypatch.setenv(
            "SGLANG_DIFFUSION_PARALLEL_SAFETENSORS", str(int(parallel_reader))
        )
    hf_config = transformers.T5Config(
        vocab_size=64, d_model=32, d_kv=8, d_ff=64, num_layers=1, num_heads=4
    )
    reference = transformers.T5EncoderModel(hf_config)
    weights = {name: p.detach().clone() for name, p in reference.named_parameters()}
    folders = {str(tmp_path / "shared"): "", str(tmp_path / "rest"): "encoder."}
    for folder, prefix in folders.items():
        os.mkdir(folder)
        part = {
            name.removeprefix(prefix): weight
            for name, weight in weights.items()
            if name.startswith("encoder.") == bool(prefix)
        }
        save_file(part, f"{folder}/model.safetensors")
    monkeypatch.setattr(TextEncoderLoader, "weight_folders", lambda *args: folders)
    config = T5Config()
    config.update_model_arch(hf_config.to_dict())
    config.arch_config.architectures = ["T5EncoderModel"]
    read_weights = TextEncoderLoader._get_all_weights
    tp_group = copy.copy(get_tp_group())
    tp_group.world_size = tp_size

    def check_checkpoint_device(self, model, *args, **kwargs):
        for name, tensor in read_weights(self, model, *args, **kwargs):
            if parallel_reader or (automatic and name != changed_weight):
                assert tensor.is_meta
            else:
                assert tensor.device.type == ("cuda" if direct_gpu else "cpu")
                torch.testing.assert_close(
                    tensor.cpu(), weights[name].to(tensor.dtype), rtol=0, atol=0
                )
            yield name, tensor

    with (
        mock.patch.object(
            TextEncoderLoader, "_get_all_weights", check_checkpoint_device
        ),
        mock.patch.object(
            text_encoder_loader, "get_folding_tp_group", return_value=tp_group
        ),
    ):
        loaded = TextEncoderLoader().load_model(
            str(tmp_path),
            config,
            SimpleNamespace(
                pipeline_config=None,
                residency_mode=lambda component: None,
                may_read_in_parallel=lambda component: automatic,
            ),
            dtype="bf16",
            component_starts_on_cpu=starts_on_cpu,
            direct_gpu_weight_loading=direct_gpu,
        )
    for name, parameter in loaded.named_parameters():
        parts = "qkv" if ".qkv_proj." in name else ["qkv_proj"]
        # rank 0 has the first part of each dimension that is split
        kept = map(slice, (parameter.shape[0] // len(parts), *parameter.shape[1:]))
        kept = tuple(kept)
        expected = torch.cat(
            [weights[name.replace(".qkv_proj.", f".{part}.")][kept] for part in parts]
        )
        assert parameter.device.type == ("cpu" if starts_on_cpu else "cuda")
        torch.testing.assert_close(
            parameter.cpu(), expected.to(parameter.dtype), rtol=0, atol=0
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_only_plain_copies_are_read_in_place(tmp_path):
    """A tensor that the encoder changes, turns or reads must keep its data, and so must
    one that shares its destination or is joined with such a tensor. A copy that was not
    planned must fail."""
    values = torch.arange(16, dtype=torch.float32).view(4, 4)
    halves = {f"fused.{part}": values[:2].clone() for part in range(2)}
    shared = {f"shared.{part}": values.clone() for part in range(2)}
    joined = {f"joined.{part}": values[:, :2].clone() for part in range(4)}
    checkpoint = {"a_scalar": torch.ones(1), **halves, **shared, **joined} | {
        name: values.clone()
        for name in (
            "changed",
            "column",
            "excluded",
            "plain",
            "read",
            "split",
            "turned",
        )
    }
    params = {
        name: torch.nn.Parameter(torch.zeros(4, 4, device="cuda"))
        for name in ("changed", "fused", "plain", "shared", "split", "turned")
    }
    params["column"] = torch.nn.Parameter(torch.zeros(4, 8, device="cuda"))
    params["joined"] = torch.nn.Parameter(torch.zeros(2, 4, 4, device="cuda"))

    @torch.no_grad()
    def load_weights(weights):
        pieces = []
        for name, weight in weights:
            param = params.get(name.split(".")[0])
            if name == "a_scalar":
                weight.item()
            elif name.startswith("fused"):
                param[2 * int(name[-1]) :][:2].copy_(weight)
            elif name == "changed":
                param.copy_(weight + 1)
            elif name == "column":
                param[:, :4].copy_(weight)
            elif name.startswith("joined"):
                pieces.append(-weight if name == "joined.3" else weight)
                if len(pieces) % 2 == 0:
                    param[int(name[-1]) // 2].copy_(torch.cat(pieces[-2:], dim=1))
            elif name == "read":
                weight.tolist()
            elif name == "shared.1":
                param.copy_(weight * 2)
            elif name == "split":
                param[:2].copy_(weight[2:])
            elif name == "turned":
                param.copy_(weight.t())
            else:
                param.copy_(weight)

    save_file(checkpoint, tmp_path / "model.safetensors")
    files = [str(tmp_path / "model.safetensors")]
    kept = checkpoint.keys() - {"excluded", "read"}
    load = plan_load(load_weights, files, kept.__contains__, torch.float32)
    assert {
        name: [part.target.data_ptr() for part in parts]
        for name, parts in load.parts.items()
    } == {
        "column": [params["column"].data_ptr()],
        "fused.0": [params["fused"].data_ptr()],
        "fused.1": [params["fused"][2:].data_ptr()],
        "joined.0": [params["joined"].data_ptr()],
        "joined.1": [params["joined"][0, :, 2:].data_ptr()],
        "plain": [params["plain"].data_ptr()],
        "split": [params["split"].data_ptr()],
    }
    assert load.others == kept - load.parts.keys()
    assert not any(param.any() for param in params.values())
    assert not plan_load(load_weights, files, checkpoint.__contains__, torch.half).parts
    with ReadInPlace(None), pytest.raises(NotImplementedError, match="no data"):
        load_weights([("plain", dict(load.tensors)["plain"])])


def test_gemma3_does_not_collect_checkpoint_tensors():
    """A direct GPU load would otherwise keep the language model on the device twice."""

    class LanguageModel(nn.Module):
        def load_weights(self, weights):
            return {name for name, _ in weights}

    model = Gemma3ForConditionalGeneration.__new__(Gemma3ForConditionalGeneration)
    nn.Module.__init__(model)
    model.language_model = LanguageModel()
    model.vision_tower = nn.Linear(2, 2)
    refs = []

    def read_weights():
        for name in (
            "model.language_model.layers.0.weight",
            "model.vision_tower.weight",
            "model.language_model.layers.1.weight",
            "model.language_model.layers.2.weight",
            "model.language_model.layers.3.weight",
        ):
            # Each of the two loops may still hold its latest tensor.
            assert sum(ref() is not None for ref in refs) <= 2
            tensor = torch.ones(2, 2)
            refs.append(weakref.ref(tensor))
            yield name, tensor
            del tensor

    assert model.load_weights(read_weights()) == {
        "vision_tower.weight",
        *(f"language_model.layers.{layer}.weight" for layer in range(4)),
    }
    assert torch.equal(model.vision_tower.weight, torch.ones(2, 2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_offloaded_encoder_builds_resident_rope_cache(
    tmp_path, single_process_model_parallel
):
    """CPU and CUDA round some cos/sin entries apart; offload must not change them."""
    hf_config = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=256,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        max_position_embeddings=40960,
        rope_theta=1000000.0,
    )
    reference = transformers.Qwen3Model(hf_config)
    save_file(
        {name: p.detach().clone() for name, p in reference.named_parameters()},
        tmp_path / "model.safetensors",
    )

    def rope_caches(starts_on_cpu):
        config = Qwen3TextConfig()
        config.update_model_arch(hf_config.to_dict())
        config.arch_config.architectures = ["Qwen3ForCausalLM"]
        with mock.patch.dict(_ROPE_DICT, clear=True):
            loaded = TextEncoderLoader().load_model(
                str(tmp_path),
                config,
                SimpleNamespace(
                    pipeline_config=None, may_read_in_parallel=lambda component: False
                ),
                dtype="bf16",
                component_starts_on_cpu=starts_on_cpu,
            )
        caches = [
            m.cos_sin_cache for m in loaded.modules() if isinstance(m, RotaryEmbedding)
        ]
        assert caches
        for cache in caches:
            assert cache.device.type == ("cpu" if starts_on_cpu else "cuda")
            assert cache.dtype == torch.bfloat16
        return [cache.cpu() for cache in caches]

    resident = rope_caches(starts_on_cpu=False)
    offloaded = rope_caches(starts_on_cpu=True)
    assert len(offloaded) == len(resident)
    for a, b in zip(offloaded, resident):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["int8", "nvfp4"])
@pytest.mark.parametrize("tensorwise", [False, True])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_comfy_embedding_checkpoint_lookup(tmp_path, backend, tensorwise, tp_size):
    embed = "model.embed_tokens"
    linear = "model.layers.0.self_attn.q_proj"
    weights = (
        torch.arange(7 * 256).reshape(7, 256).remainder(251).sub(125).to(torch.int8)
    )
    scale = (
        torch.tensor(0.0137)
        if tensorwise
        else torch.arange(1, 8).float().reshape(7, 1) / 113
    )
    marker = (
        {"format": "nvfp4", "full_precision_matrix_mult": True}
        if backend == "nvfp4"
        else {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
    )
    tensors = {
        f"{embed}.weight": weights,
        f"{embed}.weight_scale": scale,
        f"{linear}.weight": torch.ones(
            (128, 128 if backend == "nvfp4" else 256),
            dtype=torch.uint8 if backend == "nvfp4" else torch.int8,
        ),
        f"{linear}.weight_scale": torch.ones(
            (128, 16 if backend == "nvfp4" else 1),
            dtype=torch.float8_e4m3fn if backend == "nvfp4" else torch.float32,
        ),
    }
    if backend == "nvfp4":
        tensors[f"{linear}.weight_scale_2"] = torch.tensor(0.5)
    else:
        tensors[f"{linear}.comfy_quant"] = torch.tensor(
            list(json.dumps({**marker, "per_row": True}).encode()), dtype=torch.uint8
        )
    checkpoint = tmp_path / "encoder.safetensors"
    save_file(
        tensors,
        checkpoint,
        metadata={
            "_quantization_metadata": json.dumps(
                {"layers": {embed: {"format": "int8_tensorwise"}, linear: marker}}
            )
        },
    )
    config = _get_encoder_quant_config(
        {}, str(tmp_path), str(checkpoint), MiniMaxH3Qwen3VLEncoder
    )
    prefix = "model.language_model.embed_tokens"
    assert config.quantizes_embedding(prefix)
    for rank in range(tp_size):
        embedding = VocabParallelEmbedding(
            7,
            256,
            params_dtype=torch.bfloat16,
            padding_size=8,
            quant_config=config,
            prefix=prefix,
            tp_group=SimpleNamespace(world_size=tp_size, rank_in_group=rank),
        )
        embedding.weight_loader(embedding.weight, weights)
        embedding.weight_loader(embedding.weight_scale, scale)
        start = embedding.shard_indices.org_vocab_start_index
        count = embedding.shard_indices.org_vocab_end_index - start
        indices = torch.arange(count)
        actual = embedding.quant_method.embedding(embedding, indices)
        if tensorwise:
            expected = (weights[start : start + count].float() * scale).bfloat16()
            assert embedding.weight_scale.shape == ()
        else:
            expected = (
                weights[start : start + count].bfloat16()
                * scale[start : start + count].bfloat16()
            )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert embedding.weight.dtype == torch.int8
        assert torch.count_nonzero(embedding.weight[count:]) == 0


def test_embedding_rejects_a_quant_method_without_an_embedding_op():
    """A quant config that hands an embedding layer a linear-only method must be
    rejected when the layer is built, not at the first token lookup."""
    config = SimpleNamespace(
        get_quant_method=lambda layer, prefix: UnquantizedLinearMethod()
    )
    with pytest.raises(NotImplementedError, match="must implement the 'embedding'"):
        VocabParallelEmbedding(
            8,
            4,
            quant_config=config,
            tp_group=SimpleNamespace(world_size=1, rank_in_group=0),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_comfy_nvfp4_dynamic_matmul(dtype):
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("requires NVFP4 tensor cores")
    ck = pytest.importorskip("comfy_kitchen")
    layout = pytest.importorskip("comfy_kitchen.tensor.nvfp4").TensorCoreNVFP4Layout
    torch.manual_seed(42)
    x = torch.randn(33, 256, device="cuda", dtype=dtype)
    w = torch.randn(128, 256, device="cuda", dtype=dtype)
    weight_scale = w.abs().amax().float() / (448 * 6)
    packed, scales = ck.quantize_nvfp4(w, weight_scale)
    layer = nn.Module()
    layer.weight = nn.Parameter(packed, requires_grad=False)
    layer.weight_scale = nn.Parameter(scales, requires_grad=False)
    layer.weight_scale_2 = nn.Parameter(weight_scale, requires_grad=False)
    layer.output_size_per_partition = 128
    config = ComfyNvfp4Config({"proj": {"format": "nvfp4"}})
    method = ComfyNvfp4LinearMethod(config, has_pre_quant_scale=False)
    actual = method.apply(layer, x)
    x_packed, x_params = layout.quantize(x)
    expected = ck.scaled_mm_nvfp4(
        x_packed,
        packed,
        tensor_scale_a=x_params.scale,
        tensor_scale_b=weight_scale,
        block_scale_a=x_params.block_scale,
        block_scale_b=scales,
        out_dtype=x.dtype,
    )[:33]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.isfinite(actual).all()
    zero = method.apply(layer, torch.zeros_like(x))
    assert torch.isfinite(zero).all()
    assert torch.count_nonzero(zero) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_comfy_scalar_embedding_matches_kitchen_kernel():
    pytest.importorskip("comfy_kitchen")
    method = ComfyInt8EmbeddingMethod(tensorwise=True)
    layer = nn.Module()
    method.create_weights(layer, 256, [128], 256, 128, torch.bfloat16)
    layer.to("cuda")
    layer.weight.data.copy_(
        torch.arange(128 * 256, device="cuda")
        .reshape(128, 256)
        .remainder(251)
        .sub(125)
        .to(torch.int8)
    )
    layer.weight_scale.data.fill_(0.0137)
    indices = torch.tensor([0, 63, 127, 0], device="cuda")
    expected = (layer.weight[indices].float() * layer.weight_scale).bfloat16()
    torch.testing.assert_close(
        method.embedding(layer, indices), expected, rtol=0, atol=0
    )


def test_comfy_marker_conflicting_values_rejected(tmp_path):
    checkpoint = tmp_path / "encoder.safetensors"
    marker = {"format": "int8_tensorwise", "convrot": True}
    save_file(
        {
            "layer.comfy_quant": torch.tensor(
                list(json.dumps({**marker, "convrot": False}).encode()),
                dtype=torch.uint8,
            )
        },
        checkpoint,
        metadata={"_quantization_metadata": json.dumps({"layers": {"layer": marker}})},
    )
    with pytest.raises(ValueError, match="Conflicting Comfy quantization markers"):
        inspect_comfy_quant_markers([str(checkpoint)])


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("competing_index", [False, True])
@pytest.mark.usefixtures("single_process_model_parallel")
def test_native_encoder_restoration_checks_checkpoint_before_fallback(
    tmp_path, missing, competing_index
):
    config = transformers.T5Config(
        vocab_size=32,
        d_model=8,
        d_kv=4,
        d_ff=16,
        num_layers=1,
        num_heads=2,
        architectures=["T5EncoderModel"],
    )
    reference = transformers.T5EncoderModel(config)
    config.save_pretrained(tmp_path)
    weights = {name: tensor.clone() for name, tensor in reference.state_dict().items()}
    required = "encoder.final_layer_norm.weight"
    if missing:
        weights.pop(required)
    save_file(weights, tmp_path / "model.safetensors")
    if competing_index:
        # LTX-2 ships both indexes in text_encoder; only the HF one owns this model
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {name: "model.safetensors" for name in weights}})
        )
        alternate = "diffusion_pytorch_model.safetensors"
        save_file({"diffusion.weight": torch.ones(2, 2)}, tmp_path / alternate)
        (tmp_path / "diffusion_pytorch_model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"diffusion.weight": alternate}})
        )
        alternate_weights = dict(checkpoint_weights_iterator(str(tmp_path)))
        assert set(alternate_weights) == {"diffusion.weight"}
    args = ServerArgs(
        model_path="x",
        component_precisions={"text_encoder": "fp32"},
        component_residency={"text_encoder": "component-offload"},
    )
    args.pipeline_config.text_encoder_configs = (T5Config(),)
    loader = TextEncoderLoader()
    with mock.patch.object(
        loader, "load_native", side_effect=AssertionError("fallback")
    ):
        if missing:
            with pytest.raises(ComponentCheckpointUnsupportedError, match=required):
                loader.load(str(tmp_path), args, "text_encoder", "transformers")
        else:
            model, _ = loader.load(str(tmp_path), args, "text_encoder", "transformers")
            torch.testing.assert_close(
                model.state_dict()[required], weights[required], rtol=0, atol=0
            )
            assert all(not parameter.requires_grad for parameter in model.parameters())


class TestTextEncoderWeightDiscovery(unittest.TestCase):
    def test_prepare_weights_prefers_canonical_over_fp16_variant(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            canonical = model_dir / "model.safetensors"
            variant = model_dir / "model.fp16.safetensors"

            weight = torch.ones(2, 2)
            save_file({"weight": weight}, canonical)
            save_file({"weight": weight.half()}, variant)

            state = dict(checkpoint_weights_iterator(str(model_dir)))
            self.assertEqual(state["weight"].dtype, torch.float32)
            torch.testing.assert_close(state["weight"], weight)


class TestTextEncoderClassResolution(unittest.TestCase):
    """load_native must not load encoder-decoder text encoders via AutoModel.

    AutoModel maps T5/UMT5 model types to the full seq2seq class
    (T5Model/UMT5Model), whose forward needs decoder inputs and raises when the
    module is used purely as a text encoder.
    """

    def _resolve(self, is_encoder_decoder, architectures):
        config = SimpleNamespace(
            is_encoder_decoder=is_encoder_decoder, architectures=architectures
        )
        return TextEncoderLoader().resolve_native_transformers_model_class(config)

    def test_umt5_encoder_decoder_uses_encoder_only_class(self):
        self.assertIs(
            self._resolve(True, ["UMT5EncoderModel"]), transformers.UMT5EncoderModel
        )
        self.assertIs(self._resolve(True, ["UMT5Model"]), transformers.UMT5EncoderModel)
        self.assertIs(
            self._resolve(True, ["UMT5ForConditionalGeneration"]),
            transformers.UMT5EncoderModel,
        )

    def test_t5_encoder_decoder_uses_encoder_only_class(self):
        self.assertIs(
            self._resolve(True, ["T5EncoderModel"]), transformers.T5EncoderModel
        )
        self.assertIs(self._resolve(True, ["T5Model"]), transformers.T5EncoderModel)
        self.assertIs(
            self._resolve(True, ["T5ForConditionalGeneration"]),
            transformers.T5EncoderModel,
        )

    def test_mt5_encoder_decoder_uses_encoder_only_class(self):
        self.assertIs(
            self._resolve(True, ["MT5EncoderModel"]), transformers.MT5EncoderModel
        )
        self.assertIs(self._resolve(True, ["MT5Model"]), transformers.MT5EncoderModel)
        self.assertIs(
            self._resolve(True, ["MT5ForConditionalGeneration"]),
            transformers.MT5EncoderModel,
        )

    def test_non_encoder_decoder_keeps_automodel(self):
        # e.g. CLIP/Mistral/Qwen text encoders are not encoder-decoder.
        self.assertIs(self._resolve(False, ["CLIPTextModel"]), transformers.AutoModel)

    def test_unknown_architecture_falls_back_to_automodel(self):
        self.assertIs(self._resolve(True, ["NotARealClass"]), transformers.AutoModel)

    def test_tensor_parallel_encoder_keeps_checkpoint_weights_by_default(self):
        self.assertTrue(
            EncoderTensorParallelMixin.should_materialize_checkpoint_weight(
                "model.layers.0.self_attn.q_proj.weight"
            )
        )

    def test_bitsandbytes_native_load_requires_resident_encoder(self):
        loaded_encoder = nn.Linear(1, 1)
        transformers_model_class = SimpleNamespace(
            from_pretrained=mock.Mock(return_value=loaded_encoder)
        )
        server_args = SimpleNamespace(
            component_precisions={},
            pipeline_config=SimpleNamespace(text_encoder_precisions=["bf16"]),
            explicit_residency_mode=mock.Mock(return_value=None),
            require_component_resident=mock.Mock(),
            should_use_fsdp_for_component=mock.Mock(return_value=False),
            revision=None,
            trust_remote_code=False,
        )
        component_config = {
            "quantization_config": {
                "load_in_4bit": True,
                "quant_method": "bitsandbytes",
            }
        }

        loader = TextEncoderLoader()
        with (
            mock.patch.object(
                TextEncoderLoader,
                "resolve_native_transformers_model_class",
                return_value=transformers_model_class,
            ),
            mock.patch.object(
                loader,
                "target_device",
                return_value=torch.device("cuda:0"),
            ),
            mock.patch(
                "sglang.multimodal_gen.runtime.loader.component_loaders."
                "component_loader.get_hf_config",
                return_value=component_config,
            ),
        ):
            encoder = loader.load_native(
                "/model/text_encoder",
                server_args,
                "transformers",
                "text_encoder",
            )

        self.assertIs(encoder, loaded_encoder)
        server_args.require_component_resident.assert_called_once_with(
            "text_encoder",
            feature_name="Transformers quantized component",
        )
        transformers_model_class.from_pretrained.assert_called_once_with(
            "/model/text_encoder",
            config=component_config,
            trust_remote_code=False,
            revision=None,
            torch_dtype=torch.bfloat16,
            device_map={"": torch.device("cuda:0")},
        )


class TestMiniMaxH3CheckpointFilter(unittest.TestCase):
    def test_only_known_unconsumed_weights_are_filtered(self):
        encoder = MiniMaxH3Qwen3VLEncoder.__new__(MiniMaxH3Qwen3VLEncoder)
        encoder.selected_lm_layer = 50
        should_load = encoder.should_materialize_checkpoint_weight
        expected = {
            "model.language_model.layers.49.self_attn.q_proj.weight": True,
            "model.language_model.layers.50.self_attn.q_proj.weight": False,
            "model.language_model.layers.63.mlp.down_proj.weight": False,
            "model.language_model.norm.weight": False,
            "lm_head.weight": False,
            "model.language_model.rotary_emb.inv_freq": False,
            "model.visual.blocks.0.attn.qkv.weight": True,
            "model.layers.49.self_attn.q_proj.weight": True,
            "model.layers.50.self_attn.q_proj.weight": False,
            "visual.blocks.0.attn.qkv.weight": True,
            "language_model.layers.63.mlp.down_proj.weight": False,
            "module.model.language_model.layers.63.mlp.down_proj.weight": True,
        }
        self.assertEqual(
            {name: should_load(name) for name in expected},
            expected,
        )
        encoder.selected_lm_layer = 24
        self.assertTrue(
            should_load("model.language_model.layers.23.mlp.down_proj.weight")
        )
        self.assertFalse(
            should_load("model.language_model.layers.24.mlp.down_proj.weight")
        )

    def test_vision_qkv_checkpoint_name_maps_to_native_projection(self):
        encoder = MiniMaxH3Qwen3VLEncoder.__new__(MiniMaxH3Qwen3VLEncoder)
        torch.nn.Module.__init__(encoder)
        encoder.selected_lm_layer = 50
        encoder.model = torch.nn.Module()
        encoder.model.visual = torch.nn.Module()
        block = torch.nn.Module()
        block.attn = torch.nn.Module()
        block.attn.qkv_proj = torch.nn.Linear(2, 2)
        encoder.model.visual.blocks = torch.nn.ModuleList([block])

        loaded = encoder.load_weights(
            [("model.visual.blocks.0.attn.qkv.bias", torch.tensor([1.0, 2.0]))]
        )

        self.assertEqual(loaded, {"model.visual.blocks.0.attn.qkv_proj.bias"})
        torch.testing.assert_close(
            encoder.model.visual.blocks[0].attn.qkv_proj.bias,
            torch.tensor([1.0, 2.0]),
        )

    def test_mapped_host_checkpoint_keeps_text_layers_on_cuda_and_mps(self):
        from sglang.multimodal_gen.configs.models.encoders.minimax_h3_qwen3vl import (
            MiniMaxH3Qwen3VLConfig,
        )
        from sglang.multimodal_gen.runtime.loader.component_loaders import (
            text_encoder_loader,
        )

        config = MiniMaxH3Qwen3VLConfig()
        for platform, expected in (("cuda", True), ("mps", True), ("rocm", False)):
            fake = SimpleNamespace(
                is_cuda=lambda p=platform: p == "cuda",
                is_mps=lambda p=platform: p == "mps",
            )
            with mock.patch.object(text_encoder_loader, "current_platform", fake):
                self.assertEqual(
                    text_encoder_loader._maps_h3_text_layers(config, True, None, 1),
                    expected,
                    platform,
                )
                self.assertFalse(
                    text_encoder_loader._maps_h3_text_layers(config, True, None, 2)
                )
                self.assertFalse(
                    text_encoder_loader._maps_h3_text_layers(config, False, None, 1)
                )

    def test_comfy_language_checkpoint_name_maps_to_native_namespace(self):
        self._check_language_checkpoint(map_text_layers=False)

    def test_host_constrained_dense_language_weight_keeps_checkpoint_storage(self):
        self._check_language_checkpoint(map_text_layers=True)

    @staticmethod
    def _language_encoder(*, map_text_layers):
        encoder = MiniMaxH3Qwen3VLEncoder.__new__(MiniMaxH3Qwen3VLEncoder)
        torch.nn.Module.__init__(encoder)
        encoder.selected_lm_layer = 50
        encoder.model = torch.nn.Module()
        encoder.model.language_model = torch.nn.Module()
        encoder.map_text_layers = map_text_layers
        # srt's fused q/k/v projection, holding the checkpoint's
        # q_proj as a layer of its own
        layer = torch.nn.Module()
        layer.self_attn = torch.nn.Module()
        layer.self_attn.qkv_proj = torch.nn.Module()
        layer.self_attn.qkv_proj.q_proj = torch.nn.Linear(2, 2, bias=False)
        encoder.model.language_model.layers = torch.nn.ModuleList([layer])
        return encoder, layer

    def test_live_update_hands_a_mapped_projection_the_checkpoint_tensor(self):
        # the manager keeps the tensor it is given, so a file-mapped layer stays
        # mapped only if the update passes the checkpoint's own tensor
        from sglang.multimodal_gen.runtime.post_training.weights_updater import (
            _load_weights_into_module,
        )

        encoder, _ = self._language_encoder(map_text_layers=True)
        target_name = "model.language_model.layers.0.self_attn.qkv_proj.q_proj.weight"
        received = {}

        def update_cpu_weights(weights):
            received.update(weights)
            return set(weights)

        encoder.layerwise_offload_managers = [
            SimpleNamespace(
                enabled=True,
                get_cpu_weight={target_name: torch.zeros(2, 2)}.get,
                cpu_weight_is_writable=lambda name: False,
                update_cpu_weights=update_cpu_weights,
            )
        ]
        source = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

        _load_weights_into_module(
            encoder, iter([("model.layers.0.self_attn.q_proj.weight", source)])
        )

        self.assertEqual(set(received), {target_name})
        self.assertIs(received[target_name], source)

    def _check_language_checkpoint(self, *, map_text_layers):
        encoder, layer = self._language_encoder(map_text_layers=map_text_layers)
        source = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

        loaded = encoder.load_weights(
            [("model.layers.0.self_attn.q_proj.weight", source)]
        )

        target_name = "model.language_model.layers.0.self_attn.qkv_proj.q_proj.weight"
        self.assertEqual(loaded, {target_name})
        torch.testing.assert_close(layer.self_attn.qkv_proj.q_proj.weight, source)
        self.assertEqual(
            layer.self_attn.qkv_proj.q_proj.weight.data_ptr() == source.data_ptr(),
            map_text_layers,
        )


class TestMiniMaxH3ConditioningProjection(unittest.TestCase):
    @staticmethod
    def _save_projection(path, tensors):
        save_file(tensors, path, metadata={"tap": "2"})

    def test_linear_projection_and_attention_sink(self):
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as checkpoint:
            tensors = {
                "W": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
                "mean_in": torch.tensor([1.0, -1.0]),
                "std_in": torch.tensor([2.0, 4.0]),
                "mean_out": torch.tensor([0.5, -0.5]),
                "std_out": torch.tensor([2.0, 3.0]),
                "sink_out": torch.tensor([9.0, 8.0]),
            }
            self._save_projection(checkpoint.name, tensors)
            projection = MiniMaxH3ConditioningProjection(checkpoint.name)
            hidden = torch.tensor([[5.0, 3.0], [3.0, -1.0]])
            expected = (hidden - tensors["mean_in"]) / tensors["std_in"]
            expected = expected @ tensors["W"]
            expected = expected * tensors["std_out"] + tensors["mean_out"]
            expected[0] = tensors["sink_out"]

            torch.testing.assert_close(projection(hidden), expected)
            self.assertEqual(projection.tap, 2)

    def test_mlp_only_projection(self):
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as checkpoint:
            tensors = {
                "mean_in": torch.zeros(2),
                "std_in": torch.ones(2),
                "mean_out": torch.tensor([0.5]),
                "std_out": torch.tensor([2.0]),
                "mlp.0.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
                "mlp.0.bias": torch.tensor([0.25, -0.25]),
                "mlp.2.weight": torch.tensor([[2.0, -1.0]]),
                "mlp.2.bias": torch.tensor([0.75]),
            }
            self._save_projection(checkpoint.name, tensors)
            projection = MiniMaxH3ConditioningProjection(checkpoint.name)
            hidden = torch.tensor([[1.0, 2.0]])
            residual = torch.nn.functional.linear(
                hidden, tensors["mlp.0.weight"], tensors["mlp.0.bias"]
            )
            residual = torch.nn.functional.gelu(residual)
            residual = torch.nn.functional.linear(
                residual, tensors["mlp.2.weight"], tensors["mlp.2.bias"]
            )
            expected = residual * tensors["std_out"] + tensors["mean_out"]

            torch.testing.assert_close(projection(hidden), expected)

    def test_small_encoder_requires_matching_projection(self):
        config = SimpleNamespace(
            arch_config=SimpleNamespace(
                hidden_size=2560,
                checkpoint_num_hidden_layers=36,
            )
        )
        with self.assertRaisesRegex(ValueError, "conditioning_projection"):
            MiniMaxH3Qwen3VLEncoder.configure_component_paths(config, {})


class TestTextEncoderQuantization(unittest.TestCase):
    def setUp(self):
        serialized = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
        self.quant_config_patcher = mock.patch(
            "sglang.multimodal_gen.runtime.loader.component_loaders."
            "text_encoder_loader.get_quant_config",
            return_value=serialized,
        )
        self.get_quant_config = self.quant_config_patcher.start()
        self.addCleanup(self.quant_config_patcher.stop)
        self.serialized = serialized

    def _configure_h3_quantization(self, tensors, *, metadata=None):
        self.get_quant_config.return_value = None
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as checkpoint:
            save_file(tensors, checkpoint.name, metadata=metadata)
            model_config = SimpleNamespace(quant_config=None)
            with mock.patch(
                "sglang.multimodal_gen.runtime.loader.component_loaders."
                "text_encoder_loader.get_quant_config_from_safetensors_metadata",
                return_value=None,
            ):
                _configure_encoder_quantization(
                    model_config,
                    MiniMaxH3Qwen3VLEncoder,
                    {},
                    "/model/text_encoder",
                    checkpoint.name,
                    "text_encoder",
                )
        return model_config.quant_config

    def test_serialized_checkpoint_configures_native_encoder(self):
        model_config = SimpleNamespace(quant_config=None)
        _configure_encoder_quantization(
            model_config,
            TextEncoder,
            {},
            "/model/text_encoder",
            "/model/text_encoder",
            "text_encoder",
        )
        self.assertIs(model_config.quant_config, self.serialized)

    def test_explicit_online_quantization_configures_native_encoder(self):
        self.get_quant_config.return_value = None
        for method, config_cls in (
            ("convrot_int8", ConvRotInt8Config),
            ("fp8", Fp8Config),
            ("mxfp8", MXFP8Config),
        ):
            with self.subTest(method=method):
                model_config = SimpleNamespace(quant_config=None)
                _configure_encoder_quantization(
                    model_config,
                    TextEncoder,
                    {},
                    "/model/text_encoder",
                    "/model/text_encoder",
                    "text_encoder",
                    explicit_quantization=method,
                    ignored_layers=["lm_head"],
                )
                self.assertIsInstance(model_config.quant_config, config_cls)
                self.assertFalse(
                    getattr(
                        model_config.quant_config, "is_checkpoint_fp8_serialized", False
                    )
                    or getattr(
                        model_config.quant_config,
                        "is_checkpoint_int8_serialized",
                        False,
                    )
                )
                self.assertEqual(model_config.quant_config.ignored_layers, ["lm_head"])

    def test_weight_file_metadata_configures_native_encoder(self):
        model_config = SimpleNamespace(quant_config=None)
        self.get_quant_config.return_value = None
        with mock.patch(
            "sglang.multimodal_gen.runtime.loader.component_loaders."
            "text_encoder_loader.get_quant_config_from_safetensors_metadata",
            return_value=self.serialized,
        ) as get_file_quant_config:
            _configure_encoder_quantization(
                model_config,
                TextEncoder,
                {},
                "/model/text_encoder",
                "/weights/encoder.safetensors",
                "text_encoder",
            )

        self.assertIs(model_config.quant_config, self.serialized)
        get_file_quant_config.assert_called_once_with("/weights/encoder.safetensors")

    def test_comfy_int8_weight_file_configures_native_encoder(self):
        marker = json.dumps(
            {
                "format": "int8_tensorwise",
                "convrot": True,
                "convrot_groupsize": 256,
            }
        ).encode()
        quant_config = self._configure_h3_quantization(
            {
                "visual.blocks.0.attn.qkv.weight": torch.ones(
                    (2, 256), dtype=torch.int8
                ),
                "visual.blocks.0.attn.qkv.weight_scale": torch.ones((2, 1)),
                "visual.blocks.0.attn.qkv.comfy_quant": torch.tensor(
                    list(marker), dtype=torch.uint8
                ),
            },
        )

        self.assertIsInstance(quant_config, ConvRotInt8Config)
        self.assertEqual(
            set(quant_config.layer_markers),
            {"model.visual.blocks.0.attn.qkv_proj"},
        )

    def test_comfy_w4a4_weight_file_configures_native_encoder(self):
        marker = json.dumps(
            {"format": "convrot_w4a4", "convrot_groupsize": 256}
        ).encode()
        quant_config = self._configure_h3_quantization(
            {
                "model.layers.0.self_attn.q_proj.weight": torch.ones(
                    (2, 128), dtype=torch.int8
                ),
                "model.layers.0.self_attn.q_proj.weight_scale": torch.ones(2),
                "model.layers.0.self_attn.q_proj.comfy_quant": torch.tensor(
                    list(marker), dtype=torch.uint8
                ),
            },
        )

        self.assertIsInstance(quant_config, KitchenW4A4Config)
        self.assertEqual(
            set(quant_config.layer_markers),
            {"model.language_model.layers.0.self_attn.q_proj"},
        )

    def test_mixed_w4a8_weight_file_maps_embedding_and_linear_markers(self):
        layers = {
            "model.embed_tokens": {"format": "int8_tensorwise"},
            "model.layers.0.mlp.down_proj": {
                "format": "asym_w4a8_int8",
                "convrot": True,
                "group_size": 16,
                "convrot_groupsize": 256,
            },
        }
        quant_config = self._configure_h3_quantization(
            {
                "model.embed_tokens.weight": torch.ones((4, 256), dtype=torch.int8),
                "model.embed_tokens.weight_scale": torch.tensor(0.25),
                "model.layers.0.mlp.down_proj.weight": torch.ones(
                    (2, 128), dtype=torch.int8
                ),
                "model.layers.0.mlp.down_proj.weight_s_rel": torch.ones(
                    (2, 16), dtype=torch.float8_e4m3fn
                ),
                "model.layers.0.mlp.down_proj.weight_s_channel": torch.ones(2),
                "model.layers.0.mlp.down_proj.weight_codebook": torch.ones(16),
            },
            metadata={"_quantization_metadata": json.dumps({"layers": layers})},
        )

        self.assertIsInstance(quant_config, KitchenW4A8Config)
        self.assertTrue(
            quant_config.quantizes_embedding("model.language_model.embed_tokens")
        )
        self.assertIn(
            "model.language_model.layers.0.mlp.down_proj",
            quant_config.layer_markers,
        )

    def test_nvfp4_awq_weight_file_maps_embedding_and_linear_markers(self):
        layers = {
            "model.embed_tokens": {"format": "int8_tensorwise"},
            "model.layers.0.self_attn.o_proj": {
                "format": "nvfp4",
                "full_precision_matrix_mult": True,
            },
        }
        quant_config = self._configure_h3_quantization(
            {
                "model.embed_tokens.weight": torch.ones((4, 64), dtype=torch.int8),
                "model.embed_tokens.weight_scale": torch.ones(4, 1),
                "model.layers.0.self_attn.o_proj.weight": torch.full(
                    (128, 32), 0x21, dtype=torch.uint8
                ),
                "model.layers.0.self_attn.o_proj.weight_scale": torch.ones(
                    (128, 4), dtype=torch.float8_e4m3fn
                ),
                "model.layers.0.self_attn.o_proj.weight_scale_2": torch.tensor(0.5),
                "model.layers.0.self_attn.o_proj.pre_quant_scale": torch.ones(
                    64, dtype=torch.bfloat16
                ),
            },
            metadata={"_quantization_metadata": json.dumps({"layers": layers})},
        )

        self.assertIsInstance(quant_config, ComfyNvfp4Config)
        self.assertTrue(
            quant_config.quantizes_embedding("model.language_model.embed_tokens")
        )
        marker = quant_config.layer_markers[
            "model.language_model.layers.0.self_attn.o_proj"
        ]
        self.assertTrue(marker["_has_pre_quant_scale"])

    def test_nvfp4_awq_portable_linear_and_rowwise_embedding(self):
        config = ComfyNvfp4Config(
            {
                "proj": {
                    "format": "nvfp4",
                    "full_precision_matrix_mult": True,
                    "_has_pre_quant_scale": True,
                }
            }
        )
        method = ComfyFullPrecisionNvfp4LinearMethod(config, has_pre_quant_scale=True)
        layer = nn.Module()
        layer.weight = nn.Parameter(
            torch.full((128, 32), 0x21, dtype=torch.uint8), requires_grad=False
        )
        layer.weight_scale = nn.Parameter(
            torch.ones((128, 4), dtype=torch.float8_e4m3fn), requires_grad=False
        )
        layer.weight_scale_2 = nn.Parameter(torch.tensor(0.5), requires_grad=False)
        layer.pre_quant_scale = nn.Parameter(
            torch.full((64,), 2.0), requires_grad=False
        )
        inputs = torch.zeros(1, 64)
        inputs[:, 0::2] = 1

        output = method.apply(layer, inputs)

        torch.testing.assert_close(output, torch.full((1, 128), 32.0))

        embedding_method = ComfyInt8EmbeddingMethod()
        embedding = nn.Module()
        embedding_method.create_weights(
            embedding,
            input_size_per_partition=2,
            output_partition_sizes=[3],
            input_size=2,
            output_size=3,
            params_dtype=torch.bfloat16,
        )
        embedding.weight.data.copy_(torch.tensor([[1, 2], [3, 4], [5, 6]]))
        embedding.weight_scale.data.copy_(torch.tensor([[0.5], [1.0], [2.0]]))
        rows = embedding_method.embedding(embedding, torch.tensor([2, 0]))
        torch.testing.assert_close(
            rows,
            torch.tensor([[10.0, 12.0], [0.5, 1.0]], dtype=torch.bfloat16),
        )

    def test_gguf_maps_h3_names_and_drops_unused_language_layers(self):
        self.get_quant_config.return_value = None

        def meta(name: str) -> GGUFTensorMeta:
            return GGUFTensorMeta(
                ggml_type=12,
                logical_shape=(2, 256),
                stored_shape=(2, 144),
                stored_dtype=torch.uint8,
                param_name=f"{name.removesuffix('.weight')}.qweight",
            )

        checkpoint_meta = {
            name: meta(name)
            for name in (
                "model.layers.49.self_attn.q_proj.weight",
                "model.layers.50.self_attn.q_proj.weight",
                "visual.blocks.0.attn.qkv.weight",
            )
        }
        with mock.patch(
            "sglang.multimodal_gen.runtime.loader.component_loaders."
            "text_encoder_loader.read_gguf_tensor_meta",
            return_value=checkpoint_meta,
        ):
            config = _get_encoder_quant_config(
                {},
                "/model/text_encoder",
                "/weights/encoder.gguf",
                MiniMaxH3Qwen3VLEncoder,
            )

        self.assertIsInstance(config, GGUFConfig)
        encoder = MiniMaxH3Qwen3VLEncoder.__new__(MiniMaxH3Qwen3VLEncoder)
        encoder.selected_lm_layer = 50
        config.retain_tensor_meta(encoder.should_materialize_checkpoint_weight)
        self.assertEqual(
            config.quantized_prefixes,
            {"model.language_model.layers.49.self_attn.q_proj"},
        )
        vision_meta = config.tensor_meta["model.visual.blocks.0.attn.qkv_proj.weight"]
        self.assertTrue(vision_meta.dequantize_on_load)
        self.assertEqual(
            vision_meta.param_name,
            "model.visual.blocks.0.attn.qkv_proj.weight",
        )
        self.assertNotIn(
            "model.language_model.layers.50.self_attn.q_proj.weight",
            config.tensor_meta,
        )

    def test_encoder_must_use_native_loader(self):
        model_config = SimpleNamespace(quant_config=None)
        with self.assertRaisesRegex(
            ComponentCheckpointUnsupportedError, "requires an in-tree native encoder"
        ):
            _configure_encoder_quantization(
                model_config,
                nn.Module,
                {},
                "/model/text_encoder",
                "/model/text_encoder",
                "text_encoder",
            )

    def test_standard_bitsandbytes_delegates_to_transformers(self):
        component_config = {
            "quantization_config": {
                "load_in_4bit": True,
                "quant_method": "bitsandbytes",
            }
        }

        for architecture in (
            "T5EncoderModel",
            "CLIPTextModel",
            "ThirdPartyTextEncoder",
        ):
            with (
                self.subTest(architecture=architecture),
                self.assertRaisesRegex(
                    NativeComponentLoaderRequired,
                    "delegates serialized quant_method='bitsandbytes' checkpoint",
                ),
            ):
                _resolve_and_configure_encoder_quantization(
                    SimpleNamespace(
                        arch_config=SimpleNamespace(architectures=[architecture]),
                        quant_config=None,
                    ),
                    component_config,
                    "/model/text_encoder",
                    "/model/text_encoder",
                    "text_encoder",
                )
        self.get_quant_config.assert_not_called()

    def test_rejects_nonstandard_bitsandbytes_metadata_location(self):
        with self.assertRaisesRegex(
            ComponentCheckpointUnsupportedError,
            "requires a top-level quantization_config",
        ):
            _configure_encoder_quantization(
                SimpleNamespace(quant_config=None),
                TextEncoder,
                {
                    "compression_config": {
                        "load_in_4bit": True,
                        "quant_method": "bitsandbytes",
                    }
                },
                "/model/text_encoder",
                "/model/text_encoder",
                "text_encoder",
            )

    def test_bitsandbytes_8bit_delegates_to_transformers(self):
        with self.assertRaisesRegex(
            NativeComponentLoaderRequired,
            "delegates serialized quant_method='bitsandbytes' checkpoint",
        ):
            _resolve_and_configure_encoder_quantization(
                SimpleNamespace(
                    arch_config=SimpleNamespace(
                        architectures=["ThirdPartyTextEncoder"]
                    ),
                    quant_config=None,
                ),
                {
                    "quantization_config": {
                        "load_in_4bit": False,
                        "load_in_8bit": True,
                        "quant_method": "bitsandbytes",
                    }
                },
                "/model/text_encoder",
                "/model/text_encoder",
                "text_encoder",
            )

    def test_unknown_fp8_architecture_delegates_to_transformers(self):
        with self.assertRaisesRegex(
            NativeComponentLoaderRequired,
            "delegates serialized quant_method='fp8' checkpoint",
        ):
            _resolve_and_configure_encoder_quantization(
                SimpleNamespace(
                    arch_config=SimpleNamespace(
                        architectures=["ThirdPartyTextEncoder"]
                    ),
                    quant_config=None,
                ),
                {
                    "quantization_config": {
                        "quant_method": "fp8",
                        "activation_scheme": "dynamic",
                    }
                },
                "/model/text_encoder",
                "/model/text_encoder",
                "text_encoder",
            )

    def test_model_quantization_backend_bypasses_generic_lifecycle(self):
        model_config = SimpleNamespace(quant_config=None)
        with mock.patch.object(
            TextEncoder,
            "checkpoint_quantization_backend",
            "model",
        ):
            _configure_encoder_quantization(
                model_config,
                TextEncoder,
                {
                    "quantization_config": {
                        "load_in_4bit": True,
                        "quant_method": "bitsandbytes",
                    }
                },
                "/model/text_encoder",
                "/model/text_encoder",
                "text_encoder",
            )

        self.assertIsNone(model_config.quant_config)
        self.get_quant_config.assert_not_called()


class _RecordingQuantMethod:
    def __init__(self, *, error: Exception | None = None):
        self.error = error
        self.devices = []

    def process_weights_after_loading(self, layer):
        self.devices.append(layer.weight.device)
        if self.error is not None:
            raise self.error


class _QuantizedLinear(LinearBase):
    def __init__(self, quant_method):
        nn.Module.__init__(self)
        self.weight = nn.Parameter(torch.empty(2, 2), requires_grad=False)
        self.quant_method = quant_method


class _QuantizedEncoder(nn.Module):
    def __init__(self, quant_method):
        super().__init__()
        self.quantized = _QuantizedLinear(quant_method)
        self.unquantized = nn.Linear(2, 2, bias=False)


class _SRTQuantizedLinear(SrtLinearBase):
    def __init__(self, quant_method):
        nn.Module.__init__(self)
        self.weight = nn.Parameter(torch.empty(2, 2), requires_grad=False)
        self.quant_method = quant_method


class TestQuantizedTextEncoderPostprocess(unittest.TestCase):
    def test_processes_srt_quantized_linear(self):
        quant_method = _RecordingQuantMethod()
        model = _SRTQuantizedLinear(quant_method)

        processed = process_model_weights_after_loading(
            model,
            torch.device("cpu"),
            quantized_only=True,
        )

        self.assertEqual(processed, 1)
        self.assertEqual(quant_method.devices, [torch.device("cpu")])

    def test_rejects_native_encoder_without_quantized_layers(self):
        with self.assertRaisesRegex(
            ComponentCheckpointUnsupportedError,
            "does not construct quantized linear layers",
        ):
            _require_quantized_encoder_layers(nn.Linear(2, 2), "text_encoder")

    def test_online_convrot_int8_has_no_markers_to_consume(self):
        """An online convrot_int8 encoder carries no serialized markers, so the
        consumption check must pass instead of failing on the absent map."""
        _require_quantized_encoder_layers(
            _QuantizedEncoder(_RecordingQuantMethod()),
            "text_encoder",
            quant_config=ConvRotInt8Config(ignored_layers=["lm_head"]),
        )

    def test_rejects_unconsumed_comfy_marker(self):
        config = ConvRotInt8Config(
            layer_markers={
                "visual.proj": {
                    "format": "int8_tensorwise",
                    "convrot": True,
                    "convrot_groupsize": 256,
                }
            }
        )
        with self.assertRaisesRegex(
            ComponentCheckpointUnsupportedError, "did not consume"
        ):
            _require_quantized_encoder_layers(
                _QuantizedEncoder(_RecordingQuantMethod()),
                "text_encoder",
                quant_config=config,
            )

    def test_processes_quantized_layers_without_moving_the_model(self):
        quant_method = _RecordingQuantMethod()
        model = _QuantizedEncoder(quant_method)

        processed = process_model_weights_after_loading(
            model,
            torch.device("cpu"),
            quantized_only=True,
        )

        self.assertEqual(processed, 1)
        self.assertEqual(quant_method.devices, [torch.device("cpu")])
        self.assertEqual(model.unquantized.weight.device, torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_stages_only_the_quantized_layer_and_restores_it(self):
        quant_method = _RecordingQuantMethod()
        model = _QuantizedEncoder(quant_method)

        processed = process_model_weights_after_loading(
            model,
            torch.device("cuda", torch.cuda.current_device()),
            quantized_only=True,
        )

        self.assertEqual(processed, 1)
        self.assertEqual(quant_method.devices[0].type, "cuda")
        self.assertEqual(model.quantized.weight.device, torch.device("cpu"))
        self.assertEqual(model.unquantized.weight.device, torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_restores_staged_layer_when_postprocess_fails(self):
        model = _QuantizedEncoder(_RecordingQuantMethod(error=RuntimeError("boom")))

        with self.assertRaisesRegex(RuntimeError, "boom"):
            process_model_weights_after_loading(
                model,
                torch.device("cuda", torch.cuda.current_device()),
                quantized_only=True,
            )

        self.assertEqual(model.quantized.weight.device, torch.device("cpu"))
        self.assertEqual(model.unquantized.weight.device, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
