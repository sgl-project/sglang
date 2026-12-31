"""The srt-backed Qwen3-VL text model against Hugging Face's.

``test_two_ranks`` torchruns this file for the tensor-parallel cases.
"""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers.models.qwen3_vl.configuration_qwen3_vl import (
    Qwen3VLConfig,
    Qwen3VLTextConfig,
)
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextModel as HFQwen3VLTextModel,
)
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    apply_rotary_pos_emb,
)

from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_tp_group,
    maybe_init_distributed_environment_and_model_parallel,
    use_tensor_parallel_group,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    LinearBase,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from sglang.multimodal_gen.runtime.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.component_loader import (
    ComponentCheckpointUnsupportedError,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.text_encoder_loader import (
    _get_encoder_quant_config,
    _require_quantized_encoder_layers,
)
from sglang.multimodal_gen.runtime.loader.utils import set_default_torch_dtype
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.encoders import qwen3vl_text
from sglang.multimodal_gen.runtime.models.encoders.minimax_h3_qwen3vl import (
    MiniMaxH3Qwen3VLEncoder,
)
from sglang.multimodal_gen.runtime.models.encoders.qwen3vl_text import (
    Qwen3VLTextModel,
    srt_text_param_name,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.post_training.weights_updater import (
    _load_weights_into_module,
)
from sglang.srt.layers.layernorm import RMSNorm as SrtRMSNorm
from sglang.srt.layers.rotary_embedding import RotaryEmbedding as SrtRotaryEmbedding

_TWO_RANKS = int(os.environ.get("WORLD_SIZE", "1")) == 2
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
single_rank = pytest.mark.skipif(_TWO_RANKS, reason="single-rank case")
two_ranks = pytest.mark.skipif(not _TWO_RANKS, reason="launched by test_two_ranks")


class _PerProjection(QuantizationConfig):
    """Every projection on its own unquantized diffusion layer."""

    def __init__(self, row_partition=True, embedding=False):
        super().__init__()
        self.row_partition = row_partition
        self.embedding = embedding

    def get_name(self):
        return "per_projection_test"

    def get_supported_act_dtypes(self):
        return [torch.bfloat16, torch.float32]

    @classmethod
    def get_min_capability(cls):
        return 0

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def from_config(cls, config):
        return cls()

    def get_quant_method(self, layer, prefix):
        return UnquantizedLinearMethod() if isinstance(layer, LinearBase) else None

    def supports_input_partition(self, prefix, input_size_per_partition):
        return self.row_partition

    def quantizes_embedding(self, prefix):
        return self.embedding


def _text_config(num_layers=3, mrope_interleaved=True, attention_bias=False):
    rope = {
        "rope_type": "default",
        "rope_theta": 5_000_000.0,
        "mrope_section": [4, 6, 6],
    }
    if mrope_interleaved is not None:
        rope["mrope_interleaved"] = mrope_interleaved
    config = Qwen3VLTextConfig(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        rope_parameters=rope,
        attention_bias=attention_bias,
    )
    config._attn_implementation = "sdpa"
    return config


def _relative_error(actual, expected):
    actual, expected = actual.float(), expected.float()
    return ((actual - expected).norm() / expected.norm()).item()


def _row_fp8(weight):
    """Per-output-row FP8 E4M3, as the weight-only FP8 checkpoints store it."""
    scale = weight.float().abs().amax(dim=1).clamp(min=1e-12) / 448.0
    return (weight.float() / scale[:, None]).to(torch.float8_e4m3fn), scale


def _models(config, deepstack_layers, dtype=torch.bfloat16, **kwargs):
    """Hugging Face's text model, and the srt-backed model built in the current
    TP group and loaded from the same checkpoint names. With weight-only FP8,
    the reference holds the dequantized weights."""
    torch.manual_seed(0)
    ref = HFQwen3VLTextModel(config).cuda().to(dtype).eval()
    for param in ref.parameters():
        param.data.normal_(0, 0.05)
    with set_default_torch_dtype(dtype):
        model = Qwen3VLTextModel(
            config, deepstack_visual_indexes=range(deepstack_layers), **kwargs
        )
    model.cuda()
    model.load_weights(_checkpoint(ref, kwargs.get("weight_only_fp8", False)))
    return ref, model


def _checkpoint(ref, fp8=False):
    """The reference's weights as checkpoint tensors. With weight-only FP8, the
    projections are quantized and the reference takes their dequantized values."""
    for name, tensor in list(ref.state_dict().items()):
        if fp8 and name.endswith("proj.weight"):
            quantized, scale = _row_fp8(tensor)
            tensor.copy_((quantized.float() * scale[:, None]).to(tensor.dtype))
            yield name, quantized
            yield name.replace(".weight", ".weight_scale"), scale
        else:
            yield name, tensor


def _inputs(config, batch=2, seq_len=37, deepstack_layers=2, dtype=torch.bfloat16):
    gen = torch.Generator(device="cuda").manual_seed(1)
    embeds = torch.randn(
        batch, seq_len, config.hidden_size, generator=gen, device="cuda"
    ).to(dtype)
    # text, a 2x3 image grid, text: M-RoPE positions as Qwen3-VL lays them out
    text = torch.arange(10).expand(3, -1)
    t = torch.zeros(6)
    h, w = torch.arange(2).repeat_interleave(3), torch.arange(3).repeat(2)
    image = torch.stack([t, h, w]) + 10
    tail = (torch.arange(seq_len - 16) + 13).expand(3, -1)
    row = torch.cat([text, image, tail], dim=1).long()
    position_ids = row[:, None].expand(3, batch, seq_len).cuda()
    mask = torch.zeros(batch, seq_len, dtype=torch.bool, device="cuda")
    mask[:, 10:16] = True
    deepstack = [
        torch.randn(
            int(mask.sum()), config.hidden_size, generator=gen, device="cuda"
        ).to(dtype)
        for _ in range(deepstack_layers)
    ]
    return embeds, position_ids, mask, deepstack


def _reference(ref, embeds, position_ids, mask, deepstack):
    """Hugging Face's last hidden state, and each layer's output as the next
    layer reads it (deepstack features included); the last one before the
    final norm."""
    layer_outputs = []
    hooks = [
        layer.register_forward_hook(
            lambda _m, _a, out: layer_outputs.append(
                (out[0] if isinstance(out, tuple) else out).clone()
            )
        )
        for layer in ref.layers
    ]
    try:
        last = ref(
            inputs_embeds=embeds.clone(),
            position_ids=position_ids,
            visual_pos_masks=mask if deepstack else None,
            deepstack_visual_embeds=deepstack or None,
            use_cache=False,
        ).last_hidden_state
    finally:
        for hook in hooks:
            hook.remove()
    for i, embeds_i in enumerate(deepstack):
        layer_outputs[i][mask] += embeds_i
    return last, layer_outputs


def _check(
    output_hidden_states=True,
    tolerance=1e-2,
    dtype=torch.bfloat16,
    config=None,
    **kwargs,
):
    config = config or _text_config()
    ref, model = _models(config, deepstack_layers=2, dtype=dtype, **kwargs)
    embeds, position_ids, mask, deepstack = _inputs(config, dtype=dtype)
    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        expected, expected_layers = _reference(
            ref, embeds, position_ids, mask, deepstack
        )
        actual = model(
            inputs_embeds=embeds,
            position_ids=position_ids,
            visual_pos_masks=mask,
            deepstack_visual_embeds=deepstack,
            output_hidden_states=output_hidden_states,
        )
    assert _relative_error(actual.last_hidden_state, expected) < tolerance
    if output_hidden_states:
        assert len(actual.hidden_states) == len(expected_layers)
        for got, want in zip(actual.hidden_states, expected_layers):
            assert _relative_error(got, want) < tolerance
    else:
        assert actual.hidden_states is None
    return model


# Each case: kwargs for the srt-backed model.
_PROJECTION_CASES = {
    "fused": {},
    "per_projection": {"quant_config": _PerProjection()},
    "row_gathered": {"quant_config": _PerProjection(row_partition=False)},
    "replicated": {"quant_config": _PerProjection(), "replicate_projections": True},
    "weight_only_fp8": {"weight_only_fp8": True},
}


@single_rank
@pytest.mark.usefixtures("srt_runtime")
@pytest.mark.parametrize("output_hidden_states", [False, True])
def test_srt_text_model_matches_reference(output_hidden_states):
    _check(output_hidden_states)


@single_rank
@pytest.mark.usefixtures("srt_runtime")
@pytest.mark.parametrize("case", sorted(_PROJECTION_CASES))
def test_projection_layouts_match_reference(case):
    _check(**_PROJECTION_CASES[case])


@single_rank
@pytest.mark.usefixtures("srt_runtime")
def test_dense_checkpoint_projections_match_reference():
    _check(replicate_projections=True)


@single_rank
@pytest.mark.usefixtures("srt_runtime")
def test_fp32_matches_reference():
    _check(tolerance=1e-4, dtype=torch.float32)


@single_rank
@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
@pytest.mark.usefixtures("srt_runtime")
def test_fp32_encoder_keeps_the_fused_residual_norm_on_cuda():
    with set_default_torch_dtype(torch.float32):
        model = Qwen3VLTextModel(_text_config(1)).cuda()
    norm = model.layers[0].post_attention_layernorm
    x, residual = torch.randn(2, 5, 128, device="cuda").unbind()
    with torch.no_grad():
        # srt's residual-free CUDA kernel takes half precision only
        assert torch.equal(norm(x.clone()), norm.forward_native(x.clone()))
        # its fused residual kernel takes FP32
        got = norm(x.clone(), residual.clone())
        want = norm.forward_cuda(x.clone(), residual.clone())
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    with set_default_torch_dtype(torch.bfloat16):
        model = Qwen3VLTextModel(_text_config(1))
    assert all(
        m._forward_method is None for m in model.modules() if isinstance(m, SrtRMSNorm)
    )


@single_rank
@pytest.mark.usefixtures("srt_runtime")
def test_fp32_encoder_on_an_amx_cpu_reaches_no_half_precision_kernel(monkeypatch):
    from sglang.kernels import fused_op
    from sglang.srt.layers.activation import SiluAndMul

    # dispatch as on an AMX CPU, whose norm, rotary and activation kernels take
    # half precision only
    monkeypatch.setattr(qwen3vl_text, "is_cuda", lambda: False)
    monkeypatch.setattr(qwen3vl_text, "is_cpu", lambda: True)
    monkeypatch.setattr(qwen3vl_text, "cpu_has_amx_support", lambda: True)
    monkeypatch.setattr(fused_op, "_platform_key", lambda: "cpu")

    def half_precision_kernel(op, *args, **kwargs):
        raise AssertionError(f"{type(op).__name__} reached its AMX kernel")

    for op in (SrtRMSNorm, SrtRotaryEmbedding, SiluAndMul):
        monkeypatch.setattr(op, "forward_cpu", half_precision_kernel)
    config = _text_config(1)
    # srt shares a rotary per config; other tests moved theirs to the GPU
    config.max_position_embeddings = 512
    with set_default_torch_dtype(torch.float32):
        model = Qwen3VLTextModel(config)
    layer, tokens = model.layers[0], 6
    attn = layer.self_attn
    gen = torch.Generator().manual_seed(0)
    hidden = torch.randn(tokens, config.hidden_size, generator=gen)
    positions = torch.arange(tokens).expand(3, -1)
    try:
        with torch.no_grad():
            # SRT allocates empty weights for checkpoint loading. This test has no checkpoint.
            for param in model.parameters():
                param.normal_(0, 0.05, generator=gen)
            # each srt op of a decoder layer, in FP32 on the host
            x = layer.input_layernorm(hidden)
            q, k, _ = attn.qkv_proj(x)[0].split(
                [attn.q_size, attn.kv_size, attn.kv_size], dim=-1
            )
            q = attn.q_norm(q.reshape(-1, config.head_dim)).view_as(q)
            k = attn.k_norm(k.reshape(-1, config.head_dim)).view_as(k)
            attn.rotary_emb(positions, q, k)
            x, residual = layer.post_attention_layernorm(x, hidden)
            x = layer.mlp(x)
            out, _ = model.norm(x, residual)
        assert out.dtype == torch.float32 and out.isfinite().all()
    finally:
        # srt caches rotary instances per config; leave its dispatch unresolved
        for m in model.modules():
            if isinstance(m, SrtRotaryEmbedding):
                m._forward_method = None


@single_rank
@pytest.mark.usefixtures("srt_runtime")
def test_srt_text_model_without_final_norm_returns_the_residual_stream():
    config = _text_config()
    ref, model = _models(config, deepstack_layers=0)
    ref.norm = torch.nn.Identity()
    model.drop_final_norm()
    embeds, position_ids, _, _ = _inputs(config, deepstack_layers=0)
    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        expected = ref(
            inputs_embeds=embeds.clone(), position_ids=position_ids, use_cache=False
        ).last_hidden_state
        actual = model(inputs_embeds=embeds, position_ids=position_ids)
    assert _relative_error(actual.last_hidden_state, expected) < 1e-2


@single_rank
@pytest.mark.usefixtures("srt_runtime")
def test_quantized_embedding_keeps_the_checkpoint_format(tmp_path):
    # a Comfy INT8 table with per-row scales, as the loader reads it
    embed = "model.embed_tokens"
    config = _text_config(1)
    weights = (
        torch.arange(config.vocab_size * config.hidden_size)
        .reshape(config.vocab_size, config.hidden_size)
        .remainder(251)
        .sub(125)
        .to(torch.int8)
    )
    scale = torch.arange(1, config.vocab_size + 1).float()[:, None] / 4099
    checkpoint = tmp_path / "encoder.safetensors"
    save_file(
        {f"{embed}.weight": weights, f"{embed}.weight_scale": scale},
        checkpoint,
        metadata={
            "_quantization_metadata": json.dumps(
                {"layers": {embed: {"format": "int8_tensorwise"}}}
            )
        },
    )
    quant_config = _get_encoder_quant_config(
        {}, str(tmp_path), str(checkpoint), MiniMaxH3Qwen3VLEncoder
    )
    with set_default_torch_dtype(torch.bfloat16):
        model = Qwen3VLTextModel(
            config, quant_config=quant_config, prefix="model.language_model"
        )
    model.keep_whole_embedding()
    assert isinstance(model.embed_tokens, VocabParallelEmbedding)
    model.cuda()
    loaded = model.load_weights(
        [("embed_tokens.weight", weights), ("embed_tokens.weight_scale", scale)]
    )
    assert loaded == {"embed_tokens.weight", "embed_tokens.weight_scale"}
    ids = torch.tensor([0, 3, 7, config.vocab_size - 1])
    expected = weights[ids].bfloat16() * scale[ids].bfloat16()
    with torch.no_grad():
        actual = model.embed_tokens(ids.cuda()).cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@single_rank
@pytest.mark.usefixtures("srt_runtime")
def test_mrope_stays_interleaved_without_the_config_key():
    # Qwen-Image-2.1's text config names the M-RoPE sections only
    config = _text_config(mrope_interleaved=None)
    ref, model = _models(config, deepstack_layers=0)
    # a 6x6 image grid after four text tokens: the three axes differ per token
    h, w = torch.arange(6).repeat_interleave(6), torch.arange(6).repeat(6)
    positions = (torch.stack([torch.zeros(36).long(), h, w]) + 4).cuda()
    gen = torch.Generator(device="cuda").manual_seed(2)
    heads = (config.num_attention_heads, config.num_key_value_heads)
    q, k = (
        torch.randn(36, n * config.head_dim, generator=gen, device="cuda").to(
            torch.bfloat16
        )
        for n in heads
    )
    cos, sin = ref.rotary_emb(q, positions[:, None])
    expected = apply_rotary_pos_emb(
        *(x.view(1, 36, n, -1).transpose(1, 2) for x, n in zip((q, k), heads)),
        cos,
        sin,
    )
    actual = model.layers[0].self_attn.rotary_emb(positions, q.clone(), k.clone())
    for got, want in zip(actual, expected):
        assert _relative_error(got, want.transpose(1, 2).reshape(36, -1)) < 1e-2
    _check(output_hidden_states=False, config=config)


@single_rank
@pytest.mark.usefixtures("srt_runtime")
def test_fused_weight_counts_as_loaded_only_with_all_its_shards():
    config = _text_config(1)
    ref, model = _models(config, deepstack_layers=0)
    names = {name for name, _ in model.named_parameters()}
    missing = ("layers.0.self_attn.k_proj.weight", "layers.0.mlp.up_proj.weight")
    with set_default_torch_dtype(torch.bfloat16):
        partial = Qwen3VLTextModel(config).cuda()
        packed = Qwen3VLTextModel(config).cuda()
    loaded = partial.load_weights(
        (name, tensor)
        for name, tensor in ref.state_dict().items()
        if name not in missing
    )
    assert names - loaded == {
        "layers.0.self_attn.qkv_proj.weight",
        "layers.0.mlp.gate_up_proj.weight",
    }
    # a checkpoint that already packs the fused projections
    assert packed.load_weights(model.named_parameters()) == names
    for (name, got), (_, want) in zip(
        packed.named_parameters(), model.named_parameters()
    ):
        assert torch.equal(got, want), name


def _encoder(config):
    """A Qwen3-VL encoder whose language model is built from ``config``."""
    from sglang.multimodal_gen.runtime.models.encoders.qwen3vl import (
        Qwen3VLForConditionalGeneration,
    )

    arch = Qwen3VLConfig(
        text_config=config.to_dict(),
        vision_config=dict(
            hidden_size=32,
            intermediate_size=64,
            depth=1,
            num_heads=4,
            patch_size=2,
            temporal_patch_size=1,
            in_channels=3,
            num_position_embeddings=16,
            spatial_merge_size=2,
            out_hidden_size=config.hidden_size,
            deepstack_visual_indexes=[],
        ),
    )
    arch._fsdp_shard_conditions = []
    arch.stacked_params_mapping = []
    torch.manual_seed(0)
    with set_default_torch_dtype(torch.bfloat16):
        model = Qwen3VLForConditionalGeneration(
            SimpleNamespace(arch_config=arch, quant_config=None)
        )
    model = model.cuda().eval()
    for param in model.parameters():
        param.data.normal_(0, 0.02)
    model.bind_encoder_tp_group(get_tp_group())
    return model


@single_rank
@pytest.mark.usefixtures("srt_runtime")
@torch.no_grad()
def test_live_update_converts_an_fp8_tensor_as_a_fresh_load_does():
    # at TP 1 a checkpoint tensor has the parameter's local shape and is
    # written directly; an FP8 one is converted as the loader converts it
    config = _text_config(1)
    live, loaded = _encoder(config), _encoder(config)
    name = "model.language_model.layers.0.self_attn.o_proj.weight"
    before = dict(live.named_parameters())[name].clone()
    torch.manual_seed(1)
    fp8 = (torch.randn(before.shape, device="cuda") * 0.05).to(torch.float8_e4m3fn)
    _load_weights_into_module(live, iter([(name, fp8)]))
    with torch.inference_mode():
        loaded.load_weights([(name, fp8)])
    assert not torch.equal(dict(live.named_parameters())[name], before)
    for (got_name, got), (_, want) in zip(
        live.named_parameters(), loaded.named_parameters()
    ):
        assert torch.equal(got, want), got_name


@single_rank
@pytest.mark.usefixtures("srt_runtime")
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("case", sorted(_PROJECTION_CASES))
def test_live_update_of_checkpoint_projections_matches_a_fresh_load(case, bias):
    kwargs = _PROJECTION_CASES[case]
    fp8 = kwargs.get("weight_only_fp8", False)
    config = _text_config(1, attention_bias=bias)

    def load(checkpoint):
        with set_default_torch_dtype(torch.bfloat16):
            model = Qwen3VLTextModel(config, **kwargs).cuda()
        model.load_weights(checkpoint.items())
        return model

    torch.manual_seed(0)
    ref = HFQwen3VLTextModel(config).cuda().to(torch.bfloat16)
    for param in ref.parameters():
        param.data.normal_(0, 0.05)
    # the checkpoint's tensors share the reference's storage
    old = {name: tensor.clone() for name, tensor in _checkpoint(ref, fp8)}
    with torch.no_grad():
        for name in (
            "layers.0.self_attn.q_proj.weight",
            "layers.0.mlp.gate_proj.weight",
            # a split layout keeps q/k/v's bias on the fused parent
            *(["layers.0.self_attn.q_proj.bias"] if bias else []),
        ):
            ref.state_dict()[name].normal_(0, 0.05)
    new = dict(_checkpoint(ref, fp8))
    update = {n: t for n, t in new.items() if not torch.equal(t, old[n])}
    assert any("q_proj" in n for n in update) and any("gate_proj" in n for n in update)

    live = load(old)
    params = dict(live.named_parameters())
    before = {name: param.clone() for name, param in params.items()}
    _load_weights_into_module(live, iter(update.items()))
    changed = set()
    for (name, got), (_, want) in zip(
        live.named_parameters(), load(new).named_parameters()
    ):
        assert torch.equal(got, want), name
        if not torch.equal(got, before[name]):
            changed.add(name)
    assert changed == {srt_text_param_name(params, name)[0] for name in update}


@single_rank
@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
@pytest.mark.usefixtures("srt_runtime")
def test_live_update_rebuilds_promoted_weight_only_fp8_projections_in_place(
    monkeypatch,
):
    monkeypatch.setenv("SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE", "1")
    config = _text_config(1)

    def load(checkpoint):
        with set_default_torch_dtype(torch.bfloat16):
            model = Qwen3VLTextModel(config, weight_only_fp8=True).cuda()
        model.load_weights(checkpoint.items())
        return model

    torch.manual_seed(0)
    ref = HFQwen3VLTextModel(config).cuda().to(torch.bfloat16)
    for param in ref.parameters():
        param.data.normal_(0, 0.05)
    old = {name: tensor.clone() for name, tensor in _checkpoint(ref, fp8=True)}
    with torch.no_grad():
        for name in (
            "layers.0.self_attn.q_proj.weight",
            "layers.0.self_attn.o_proj.weight",
            "layers.0.mlp.gate_proj.weight",
        ):
            ref.state_dict()[name].normal_(0, 0.05)
    new = dict(_checkpoint(ref, fp8=True))
    update = {n: t for n, t in new.items() if not torch.equal(t, old[n])}

    live = load(old)
    embeds, position_ids, _, _ = _inputs(config, deepstack_layers=0)
    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        before_out = live(
            inputs_embeds=embeds.clone(), position_ids=position_ids
        ).last_hidden_state.clone()

    promoted = {
        name: (param, param.data_ptr())
        for name, param in live.named_parameters()
        if name.endswith("proj.weight") and param.dtype == torch.bfloat16
    }
    assert promoted, "expected CUDA warmup to promote weight-only FP8 projections"

    _load_weights_into_module(live, iter(update.items()))
    live_params = dict(live.named_parameters())
    for name, (orig_param, orig_ptr) in promoted.items():
        assert live_params[name] is orig_param
        assert live_params[name].data_ptr() == orig_ptr
        assert live_params[name].dtype == torch.bfloat16

    fresh = load(new)
    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        got = live(
            inputs_embeds=embeds.clone(), position_ids=position_ids
        ).last_hidden_state
        want = fresh(
            inputs_embeds=embeds.clone(), position_ids=position_ids
        ).last_hidden_state
    assert torch.equal(got, want)
    assert not torch.equal(got, before_out)
    fresh_params = dict(fresh.named_parameters())
    for name in promoted:
        assert torch.equal(live_params[name], fresh_params[name]), name


@single_rank
@pytest.mark.usefixtures("srt_runtime")
def test_quantized_layer_check_counts_the_checkpoint_projections():
    # every projection dense inside srt's quantization-aware layers
    with set_default_torch_dtype(torch.bfloat16):
        model = Qwen3VLTextModel(_text_config(1), quant_config=_PerProjection())
    with pytest.raises(ComponentCheckpointUnsupportedError, match="does not construct"):
        _require_quantized_encoder_layers(model, "text_encoder")


@single_rank
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA GPUs")
def test_two_ranks():
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
    cmd += ["--nproc-per-node=2", "-m", "pytest", "-q", __file__]
    subprocess.run(cmd, check=True, timeout=1200)


@pytest.fixture(scope="module")
def tensor_parallel():
    from sglang.srt.runtime_context import get_context, publish
    from sglang.srt.server_args import ServerArgs as SrtServerArgs

    maybe_init_distributed_environment_and_model_parallel(tp_size=2, sp_size=1)
    if get_context()._server_args is None:
        publish(
            SrtServerArgs(model_path="dummy", tp_size=2),
            role="diffusion_gpu_worker",
        )
    with use_tensor_parallel_group(get_tp_group()):
        yield


@two_ranks
@pytest.mark.usefixtures("tensor_parallel")
@pytest.mark.parametrize("output_hidden_states", [False, True])
def test_tensor_parallel_srt_text_model_matches_reference(output_hidden_states):
    _check(output_hidden_states)


@two_ranks
@pytest.mark.usefixtures("tensor_parallel")
@pytest.mark.parametrize("case", sorted(_PROJECTION_CASES))
def test_tensor_parallel_projection_layouts_match_reference(case):
    _check(**_PROJECTION_CASES[case])


@two_ranks
@pytest.mark.usefixtures("tensor_parallel")
def test_whole_embedding_matches_the_sharded_table():
    config = _text_config(1)
    torch.manual_seed(0)
    table = torch.randn(config.vocab_size, config.hidden_size).to(torch.bfloat16)
    ids = torch.randint(config.vocab_size, (2, 37), device="cuda")
    sharded = Qwen3VLTextModel(config)
    whole = Qwen3VLTextModel(config)
    whole.keep_whole_embedding()
    assert (sharded.embed_tokens.tp_size, whole.embed_tokens.tp_size) == (2, 1)
    for model in (sharded, whole):
        model.cuda().to(torch.bfloat16)
        model.load_weights([("embed_tokens.weight", table)])
        with torch.no_grad():
            assert torch.equal(model.embed_tokens(ids), table.cuda()[ids])


@two_ranks
@pytest.mark.usefixtures("tensor_parallel")
@pytest.mark.parametrize("whole", [False, True])
def test_mapped_h3_encoder_keeps_a_whole_table_in_checkpoint_storage(whole):
    config = _text_config(1)
    # the same table and ids on both ranks
    gen = torch.Generator().manual_seed(3)
    table = torch.randn(config.vocab_size, config.hidden_size, generator=gen)
    table = table.to(torch.bfloat16)
    with set_default_torch_dtype(torch.bfloat16):
        text = Qwen3VLTextModel(config)
    if whole:
        text.keep_whole_embedding()
    encoder = MiniMaxH3Qwen3VLEncoder.__new__(MiniMaxH3Qwen3VLEncoder)
    torch.nn.Module.__init__(encoder)
    encoder.selected_lm_layer = 1
    encoder._keep_checkpoint_mapping = True
    encoder.model = torch.nn.Module()
    encoder.model.language_model = text
    name = "model.language_model.embed_tokens.weight"
    assert encoder.load_weights([(name, table)]) == {name}
    # the sharded table is a copy of this rank's rows
    weight = text.embed_tokens.weight
    assert (weight.data_ptr() == table.data_ptr()) == whole
    ids = torch.randint(config.vocab_size, (2, 37), generator=gen)
    with torch.no_grad():
        assert torch.equal(text.cuda().embed_tokens(ids.cuda()), table.cuda()[ids])
