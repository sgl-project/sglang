"""Regression tests for GPT-OSS pipeline-parallel weight loading (#54047).

Under ``pp_size > 1``, non-owned decoder slots are ``PPMissingLayer`` instances
that lack ``.mlp`` submodules. MXFP4 and Quark expert loaders must skip weights
for non-owned stages before submodule lookup, and the general loader must skip
non-owned stages before materializing lazy dequantization wrappers.
"""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from transformers import GptOssConfig

from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
from sglang.srt.layers.quantization.quark import weights as quark_weights
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
from sglang.srt.models.gpt_oss import GptOssForCausalLM
from sglang.srt.runtime_context import SpawnRanks, create_context, use_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@contextmanager
def pp_stage(rank, size, quant_config):
    config = GptOssConfig(
        num_hidden_layers=6,
        num_local_experts=2,
        num_experts_per_tok=1,
        hidden_size=64,
        intermediate_size=64,
        head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        max_position_embeddings=32,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        dtype=torch.bfloat16,
    )
    context = create_context(
        ServerArgs(
            model_path="dummy", device="cpu", pp_size=size, moe_runner_backend="triton"
        ),
        role="test",
        ranks=SpawnRanks(world_rank=rank),
    )
    pp_group = SimpleNamespace(is_first_rank=rank == 0, is_last_rank=rank == size - 1)
    with (
        use_context(context),
        context.parallel.override(pp_group=pp_group),
        torch.device("cpu"),
    ):
        yield GptOssForCausalLM(config, quant_config)


def checkpoint(model):
    """Encode known parameter values in packed or unquantized checkpoint layout."""
    packed = model.quant_config is not None
    expert_names = {
        "w13_weight": "gate_up_proj_blocks" if packed else "gate_up_proj",
        "w2_weight": "down_proj_blocks" if packed else "down_proj",
        "w13_weight_scale": "gate_up_proj_scales",
        "w2_weight_scale": "down_proj_scales",
        "w13_weight_bias": "gate_up_proj_bias",
        "w2_weight_bias": "down_proj_bias",
    }
    weights, expected = [], {}
    for i, (name, param) in enumerate(model.named_parameters(), start=1):
        value = (torch.arange(param.numel()).reshape(param.shape) % 31 + i).to(
            param.dtype
        )
        expected[name] = value
        if ".mlp.experts." in name:
            prefix, suffix = name.rsplit(".", 1)
            name = f"{prefix}.{expert_names[suffix]}"
            if name.endswith("_blocks"):
                value = value.unflatten(-1, (-1, 16))
            elif not packed and suffix.endswith("_weight"):
                value = value.transpose(-2, -1).contiguous()
        elif ".qkv_proj." in name:
            if packed:
                for shard, tensor in zip(("q", "k", "v"), value.split((64, 32, 32))):
                    weights.append(
                        (name.replace(".qkv_proj.", f".{shard}_proj."), tensor)
                    )
                continue
            name = f"block.{get_layer_id(name)}.attn.qkv.{name.rsplit('.', 1)[1]}"
        weights.append((name, value))
    return weights, expected


@pytest.mark.parametrize("size,rank", [(2, 0), (2, 1), (3, 0), (3, 1), (3, 2)])
@pytest.mark.parametrize("packed", [True, False], ids=["mxfp4", "unquantized"])
def test_load_weights_on_pp_stage(size, rank, packed):
    quant_config = Mxfp4Config(is_checkpoint_mxfp4_serialized=True) if packed else None
    with pp_stage(0, 1, quant_config) as full:
        weights, expected = checkpoint(full)

    with pp_stage(rank, size, quant_config) as model:
        start, end = rank * 6 // size, (rank + 1) * 6 // size
        assert (model.start_layer, model.end_layer) == (start, end)
        for i, layer in enumerate(model.model.layers):
            assert isinstance(layer, PPMissingLayer) == (not start <= i < end)
        model.load_weights(iter(weights))

        # GPT-OSS replicates lm_head across stages, while the embedding and
        # final norm are allocated on the first and last stage respectively.
        local = {}
        for name, tensor in expected.items():
            layer_id = get_layer_id(name)
            if layer_id is not None and not start <= layer_id < end:
                continue
            if name == "model.embed_tokens.weight" and rank != 0:
                continue
            if name == "model.norm.weight" and rank != size - 1:
                continue
            local[name] = tensor
        params = dict(model.named_parameters())
        assert params.keys() == local.keys()
        for name, tensor in local.items():
            torch.testing.assert_close(params[name], tensor, rtol=0, atol=0, msg=name)


def test_quark_per_expert_bias_on_middle_stage(monkeypatch):
    # Quark writes this shared fused bias directly; its AMD runner isn't needed.
    monkeypatch.setattr(quark_weights, "_is_cuda", False)
    with pp_stage(1, 3, None) as model:
        weights = [
            (
                f"model.layers.{i}.mlp.experts.0.down_proj.bias",
                torch.full((64,), i + 1.0),
            )
            for i in range(6)
        ]
        quark_weights.load_gptoss_weight_quark(
            model, weights, is_nextn=False, weight_name_mapping=None
        )
        for i in range(model.start_layer, model.end_layer):
            bias = model.model.layers[i].mlp.experts.w2_weight_bias[0]
            torch.testing.assert_close(bias, torch.full_like(bias, i + 1.0))


def test_skip_dequantizing_mapped_weights_on_another_stage(monkeypatch):
    name = "block.0.mlp.mlp1_weight"
    weights = [
        (f"{name}.blocks", torch.empty((2, 128, 2, 16), dtype=torch.uint8)),
        (f"{name}.scales", torch.empty((2, 128, 2), dtype=torch.uint8)),
    ]
    monkeypatch.setattr(
        "sglang.srt.models.gpt_oss._dequant_mlp_weight",
        lambda **kwargs: pytest.fail("attempted to dequantize a nonlocal layer"),
    )
    with pp_stage(1, 2, None) as model:
        model.load_weights(
            weights,
            weight_name_mapping={name: "model.layers.0.mlp.experts.gate_up_proj"},
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
