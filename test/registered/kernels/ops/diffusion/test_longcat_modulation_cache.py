"""LongCat single-stream blocks, request-local conditioning and capture fallbacks."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import sglang.multimodal_gen.runtime.layers.linear as linear
import sglang.multimodal_gen.runtime.models.dits.longcat_image as longcat
from sglang.multimodal_gen.configs.pipeline_configs.longcat_image import (
    LongCatImagePipelineConfig,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    DENOISING_LOOP_STATE,
    set_forward_context,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")


@torch.inference_mode()
def test_wrapped_projection_does_not_reuse_cached_modulation():
    norm = longcat._LongCatAdaLayerNormZeroSingle(16)
    emb = torch.randn(1, 16)
    cache = {id(norm): norm.linear(norm.silu(emb)).chunk(3, dim=1)}
    first = longcat._longcat_modulation(norm, emb, cache, 3)
    assert all(
        torch.equal(a, b)
        for a, b in zip(first, norm.linear(norm.silu(emb)).chunk(3, dim=1))
    )
    norm.linear = nn.Sequential(norm.linear, nn.Identity())
    emb.add_(1)
    actual = longcat._longcat_modulation(norm, emb, cache, 3)
    expected = norm.linear(norm.silu(emb)).chunk(3, dim=1)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))


class _SDPA(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, q, k, v, **kwargs):
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2)


def _make_test_model(num_single_layers):
    config = LongCatImagePipelineConfig()
    arch = config.dit_config.arch_config
    arch.num_layers = 1
    arch.num_single_layers = num_single_layers
    arch.num_attention_heads = 2
    arch.joint_attention_dim = 32
    with (
        patch.object(longcat, "get_tp_world_size", return_value=1),
        patch.object(
            linear,
            "get_tp_group",
            return_value=SimpleNamespace(all_gather=lambda value, dim: value),
        ),
        patch.object(linear, "get_group_size", return_value=1),
        patch.object(linear, "get_group_rank", return_value=0),
        patch.object(longcat, "USPAttention", _SDPA),
    ):
        model = (
            longcat.LongCatImageTransformer2DModel(config.dit_config).cuda().bfloat16()
        )
    for parameter in model.parameters():
        parameter.normal_(std=0.02)
    return model


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_model_prepares_time_conditioning_per_request_and_skips_capture():
    torch.manual_seed(42)
    model = _make_test_model(1)
    norms = [
        model.transformer_blocks[0].norm1,
        model.transformer_blocks[0].norm1_context,
        model.single_transformer_blocks[0].norm,
    ]
    calls = []
    activations = []
    time_embeddings = []
    handles = [
        norm.linear.register_forward_hook(lambda *args: calls.append(1))
        for norm in norms
    ]
    handles += [
        norm.silu.register_forward_hook(lambda *args: activations.append(1))
        for norm in norms
    ]
    handles.append(
        model.time_embed.register_forward_hook(lambda *args: time_embeddings.append(1))
    )
    x = torch.randn(1, 8, 64, device="cuda", dtype=torch.bfloat16)
    texts = [
        torch.randn(1, 4, 32, device="cuda", dtype=torch.bfloat16) for _ in range(2)
    ]
    img_ids = torch.arange(24, device="cuda").reshape(8, 3).float()
    txt_ids = torch.zeros(4, 3, device="cuda")
    timestep = torch.tensor([500], device="cuda", dtype=torch.bfloat16)
    server = SimpleNamespace(
        enable_breakable_cuda_graph=False, enable_cfg_parallel=False, sp_degree=1
    )
    batch = SimpleNamespace(
        do_classifier_free_guidance=True,
        extra={},
        timesteps=torch.tensor([500, 480], device="cuda"),
    )

    def run(text):
        return model(
            x,
            encoder_hidden_states=text,
            timestep=timestep,
            img_ids=img_ids,
            txt_ids=txt_ids,
        )

    with patch.object(longcat, "get_global_server_args", return_value=server):
        for step, value in [(0, 500), (1, 480), (0, 600)]:
            if value == 600:
                batch = SimpleNamespace(
                    do_classifier_free_guidance=True,
                    extra={},
                    timesteps=torch.tensor([600], device="cuda"),
                )
            timestep.fill_(value)
            expected = [run(text) for text in texts]
            calls.clear()
            activations.clear()
            time_embeddings.clear()
            with set_forward_context(step, None, batch):
                actual = [run(text) for text in texts]
            assert len(calls) == (6 if value == 500 else 0 if value == 480 else 3)
            assert len(activations) == 0
            assert len(time_embeddings) == (
                2 if value == 500 else 0 if value == 480 else 1
            )
            assert all(torch.equal(a, b) for a, b in zip(actual, expected))
            state = batch.extra[DENOISING_LOOP_STATE]["longcat_modulations"][id(model)]
            assert state[0] is batch.timesteps
            assert len(state[3]) == len(batch.timesteps)
            assert len(state[3][step]) == 3

        for flag in ["enable_breakable_cuda_graph", "enable_cfg_parallel"]:
            setattr(server, flag, True)
            calls.clear()
            with set_forward_context(0, None, batch):
                assert torch.equal(run(texts[0]), expected[0])
            assert len(calls) == 3
            setattr(server, flag, False)
        server.sp_degree = 2
        with set_forward_context(0, None, batch):
            assert model._time_conditioning(x) is None
        server.sp_degree = 1
        model.layerwise_offload_managers = [object()]
        with set_forward_context(0, None, batch):
            assert model._time_conditioning(x) is None
        model.layerwise_offload_managers = []
        graph = torch.cuda.CUDAGraph()
        with set_forward_context(0, None, batch), torch.cuda.graph(graph):
            captured = run(texts[0])
        timestep.fill_(400)
        graph.replay()
        assert torch.equal(captured, run(texts[0]))
    for handle in handles:
        handle.remove()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_single_stream_preserves_the_text_prefix_and_block_hooks():
    model = _make_test_model(2)
    image = torch.randn(1, 8, 64, device="cuda", dtype=torch.bfloat16)
    text = torch.randn(1, 4, 32, device="cuda", dtype=torch.bfloat16)
    joint_outputs = []
    last_inputs = []

    def check_second_input(module, args, kwargs):
        assert kwargs["text_seq_len"] == text.shape[1]
        assert kwargs["hidden_states"] is joint_outputs[0]

    first, second = model.single_transformer_blocks
    with (
        first.register_forward_hook(lambda m, args, out: joint_outputs.append(out)),
        second.register_forward_pre_hook(check_second_input, with_kwargs=True),
        second.register_forward_hook(lambda m, args, out: joint_outputs.append(out)),
        model.norm_out.register_forward_pre_hook(
            lambda m, args: last_inputs.append(args[0])
        ),
    ):
        model(
            image,
            encoder_hidden_states=text,
            timestep=torch.tensor([500], device="cuda", dtype=torch.bfloat16),
            img_ids=torch.arange(24, device="cuda").reshape(8, 3).float(),
            txt_ids=torch.zeros(4, 3, device="cuda"),
        )
    assert len(joint_outputs) == 2
    assert len(last_inputs) == 1
    assert last_inputs[0].shape[1] == image.shape[1]
    assert torch.equal(last_inputs[0], joint_outputs[-1][:, text.shape[1] :])
