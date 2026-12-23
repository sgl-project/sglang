# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.configuration_neo_chat import (
    NEOLLMConfig,
    NEOMoELLMConfig,
)
from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.modeling_fm_modules import (
    FlowMatchingHead,
)
from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.modeling_qwen3 import (
    Qwen3ForCausalLM,
    _generation_projection,
)
from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.modeling_qwen3_moe import (
    Qwen3MoeForCausalLM,
    Qwen3MoeMLP,
    Qwen3MoeSparseMoeBlock,
)
from sglang.multimodal_gen.runtime.platforms import current_platform


@pytest.mark.parametrize("moe", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_sensenova_backbone_prefix_cache_and_generation(moe, dtype):
    config = (NEOMoELLMConfig if moe else NEOLLMConfig)(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=32,
        max_position_embeddings_hw=32,
        num_experts=3,
        num_experts_per_tok=2,
        moe_intermediate_size=24,
        gen_num_experts=2,
        gen_num_experts_per_tok=1,
        gen_moe_intermediate_size=16,
        mlp_only_layers=[0],
        decoder_sparse_step=1,
    )
    config._attn_implementation = "eager"
    device = torch.device(current_platform.device_type)
    model = (
        (Qwen3MoeForCausalLM if moe else Qwen3ForCausalLM)(config)
        .to(device=device, dtype=dtype)
        .eval()
    )
    assert model._can_compile_fullgraph is (not moe)
    assert model._can_record_outputs["hidden_states"] is type(model.model.layers[0])
    if moe:
        assert isinstance(model.model.layers[0].mlp, Qwen3MoeMLP)
        assert isinstance(model.model.layers[1].mlp, Qwen3MoeSparseMoeBlock)
        assert all(layer.mlp_mot_gen.num_experts == 2 for layer in model.model.layers)
    tokens = torch.tensor([[1, 2, 3]], device=device)
    prefix = model(
        input_ids=tokens, labels=tokens, use_cache=True, output_hidden_states=True
    )
    assert prefix.logits.shape == (1, 3, 32) and prefix.loss.isfinite()
    assert len(prefix.hidden_states) == config.num_hidden_layers + 1
    cache = prefix.past_key_values
    snapshots = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]
    image = torch.randn(1, 4, 32, device=device, dtype=dtype)
    indexes = torch.tensor([[[3, 3, 3, 3], [0, 0, 1, 1], [0, 1, 0, 1]]], device=device)
    kwargs = dict(
        inputs_embeds=image,
        indexes=indexes,
        past_key_values=cache,
        attention_mask={"full_attention": None},
        use_cache=True,
        update_cache=False,
        image_gen_indicators=torch.ones(1, 4, dtype=torch.bool, device=device),
    )
    first = model.model(**kwargs)
    second = model.model(**kwargs)
    assert first.past_key_values is second.past_key_values is cache
    torch.testing.assert_close(
        first.last_hidden_state, second.last_hidden_state, rtol=0, atol=0
    )
    for layer, expected in zip(cache.layers, snapshots):
        torch.testing.assert_close((layer.keys, layer.values), expected, rtol=0, atol=0)
    kwargs["image_gen_indicators"][0, 0] = False
    with pytest.raises(NotImplementedError, match="Mixed und/gen"):
        model.model(**kwargs)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires CUDA graph capture",
)
@torch.inference_mode()
def test_prefix_graph_replays_current_inputs_and_owns_its_cache():
    from types import SimpleNamespace
    from unittest.mock import patch

    from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.modeling_neo_chat import (
        NEOChatModel,
    )
    from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.modeling_qwen3 import (
        create_block_causal_mask,
    )

    config = NEOLLMConfig(
        vocab_size=32,
        hidden_size=128,
        intermediate_size=192,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        max_position_embeddings=32,
        max_position_embeddings_hw=32,
    )
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).eval()
    chat = SimpleNamespace(language_model=model)
    runner = model.model.generation_graph_for_request(warmup=True)

    def prefill(tokens, graph):
        t = torch.arange(len(tokens), device="cuda")
        zeros = torch.zeros_like(t)
        cache, hidden = NEOChatModel._t2i_prefix_forward(
            chat,
            torch.tensor([tokens], device="cuda"),
            torch.stack((t, zeros, zeros)),
            {"full_attention": create_block_causal_mask(t[None])},
            graph=graph,
        )
        return hidden, [(layer.keys, layer.values) for layer in cache.layers]

    live = (runner, False)
    first = [1, 2, 3]
    saved = prefill(first, (runner, True))
    (entry,) = runner.prefix.entries.values()
    assert entry.num_segments == 1
    with patch.object(runner.prefix, "replay", wraps=runner.prefix.replay) as replay:
        for tokens in ([3, 2, 1], [8, 9, 7, 4, 1]):
            torch.testing.assert_close(
                prefill(tokens, live), prefill(tokens, None), rtol=0, atol=0
            )
        chat._layer_offload_phase_callback = lambda phase: None
        prefill(first, live)
        assert replay.call_count == 1
    torch.testing.assert_close(saved, prefill(first, None), rtol=0, atol=0)
    model.model.release_cuda_graphs()
    assert not runner.prefix.entries


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires CUDA",
)
@torch.inference_mode()
@pytest.mark.parametrize("width", [64, 128])
def test_cfg_projection_keeps_branch_order_and_hooks(width):
    from unittest.mock import patch

    layer = torch.nn.Linear(128, width, bias=False, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(2, 37, 128, device="cuda", dtype=torch.bfloat16)
    expected = torch.cat([layer(branch) for branch in x.chunk(2)])
    with patch.object(torch, "cat", side_effect=AssertionError("unexpected cat")):
        actual = _generation_projection(layer, x, True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with layer.register_forward_hook(lambda module, args, out: out.neg()):
        actual = _generation_projection(layer, x, True)
    torch.testing.assert_close(actual, -expected, rtol=0, atol=0)
    biased = torch.nn.Linear(128, width, device="cuda", dtype=torch.bfloat16)
    expected = torch.cat([biased(branch) for branch in x.chunk(2)])
    torch.testing.assert_close(
        _generation_projection(biased, x, True), expected, rtol=0, atol=0
    )


@torch.inference_mode()
def test_sensenova_deep_fm_head_maps_tokens_with_timesteps():
    """Checkpoints with fm_head_layers > 2 build FlowMatchingHead, which must
    construct and map (tokens, hidden) plus per-token timesteps to pixels."""
    head = FlowMatchingHead(input_dim=8, out_dim=12, dim=16, layers=3)
    assert {
        "net.time_embed.mlp.0.weight",
        "net.input_proj.weight",
        "net.res_blocks.2.adaLN_modulation.1.weight",
        "net.final_layer.adaLN_modulation.1.weight",
        "net.final_layer.linear.weight",
    } <= set(head.state_dict())
    out = head(torch.randn(5, 8), torch.rand(()).repeat(5))
    assert out.shape == (5, 12)


def _generation_config():
    return NEOLLMConfig(
        vocab_size=32,
        hidden_size=128,
        intermediate_size=192,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        max_position_embeddings=32,
        max_position_embeddings_hw=32,
    )


def _generation_prefix(model, tokens, batch_size):
    from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.modeling_neo_chat import (
        NEOChatModel,
        prepare_flash_kv_cache,
    )
    from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.modeling_qwen3 import (
        create_block_causal_mask,
    )

    ids = torch.atleast_2d(torch.tensor(tokens, device="cuda"))
    valid = ids != 0
    lengths = valid.sum(1)
    positions = torch.arange(ids.size(1), device="cuda").expand_as(ids)
    zeros = torch.zeros_like(positions)
    cache = model.model(
        input_ids=ids,
        indexes=torch.stack((positions, zeros, zeros), dim=1).squeeze(0),
        attention_mask={"full_attention": create_block_causal_mask(positions, valid)},
        use_cache=True,
    ).past_key_values
    prepare_flash_kv_cache(
        cache,
        current_len=4,
        batch_size=batch_size,
        prefix_lengths=lengths if batch_size > 1 else None,
    )
    indexes = NEOChatModel._build_t2i_image_indexes(
        model, 2, 2, lengths if ids.size(0) > 1 else ids.size(1), ids.device
    )
    return indexes, cache


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires CUDA graph capture",
)
@torch.inference_mode()
def test_dense_generation_graph_uses_each_requests_prefix():
    from types import SimpleNamespace
    from unittest.mock import patch

    from sglang.multimodal_gen.runtime.managers.memory_managers.memory_occupation_controller import (
        MemoryOccupationController,
    )
    from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.generation_graph import (
        generation_graph,
    )

    config = _generation_config()
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).eval()
    image = torch.randn(2, 4, 128, device="cuda", dtype=torch.bfloat16)
    runner = model.model.generation_graph_for_request(warmup=True)

    def predict(tokens, graph, batch_size=1):
        indexes, cache = _generation_prefix(model, tokens, batch_size)
        context = generation_graph.set(graph)
        try:
            result = model.model(
                inputs_embeds=image[:batch_size],
                indexes=indexes,
                image_gen_indicators=torch.ones(
                    batch_size, 4, dtype=torch.bool, device="cuda"
                ),
                attention_mask={"full_attention": None},
                past_key_values=cache,
                use_cache=True,
                update_cache=False,
            )
        finally:
            generation_graph.reset(context)
        return result.last_hidden_state.clone(), [
            (layer.flash_k_cache.clone(), layer.flash_v_cache.clone())
            for layer in cache.layers
        ]

    results = []
    for i, tokens in enumerate(([1, 2, 3], [8, 9, 7, 4, 1], [1, 2, 3])):
        expected = predict(tokens, None)
        actual = predict(tokens, (runner, i == 0))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert len(runner.entries) == 1
        assert next(iter(runner.entries.values())).num_segments == 3
        results.append(actual[0])
    assert torch.equal(results[0], results[2])
    assert not torch.equal(results[0], results[1])

    def check_pair(tokens, warmup):
        expected = predict(tokens, None, batch_size=2)
        actual = predict(tokens, (runner, warmup), batch_size=2)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # A singleton warmup leaves pairs on the eager path until a pair warmup.
    pair = [[1, 2, 0], [3, 4, 5]]
    shared = [6, 7]
    check_pair(pair, False)
    assert len(runner.entries) == 1

    # Per-prompt and shared CFG indexes have distinct ranks. Swap the short
    # lane and change the padded width without capturing another graph.
    check_pair(pair, True)
    check_pair(shared, True)
    assert len(runner.entries) == 3
    image.neg_()
    with patch.object(runner, "replay", wraps=runner.replay) as replay:
        check_pair([[9, 8, 7, 6], [5, 0, 0, 0]], False)
        check_pair(shared, False)
        assert replay.call_count == 2

    controller = MemoryOccupationController(
        SimpleNamespace(modules={"model": model}), rank=0, use_fsdp_inference=False
    )
    assert controller.release_memory_occupation()["success"]
    assert not runner.entries
    assert controller.resume_memory_occupation()["success"]
    assert model.model.generation_graph_for_request(warmup=False) is None
    new_runner = model.model.generation_graph_for_request(warmup=True)
    assert new_runner is not runner
    expected = predict([8, 9, 7, 4, 1], None)
    for warmup in (True, False):
        actual = predict([8, 9, 7, 4, 1], (new_runner, warmup))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires CUDA graph capture",
)
@torch.inference_mode()
def test_high_cfg_graph_tracks_both_live_prefixes():

    config = _generation_config()
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).eval()
    image = torch.randn(1, 4, 128, device="cuda", dtype=torch.bfloat16)
    runner = model.model.generation_graph_for_request(warmup=True)

    def cfg(positive, negative, warmup=False, hidden=image):
        a, pos = _generation_prefix(model, positive, hidden.shape[0])
        b, neg = _generation_prefix(model, negative, hidden.shape[0])
        value = runner.predict_cfg(hidden, a, b, (pos, neg), warmup)
        assert runner.transformer.cache.get(None) is None
        return value

    indexes, cache = _generation_prefix(model, [1, 2, 3], 1)
    single = runner.predict(image, indexes, cache, warmup=True)
    assert len(runner.entries) == 1
    # A warm single-branch entry must not serve a paired prediction.
    short, long = [1, 2, 3], [8, 9, 7, 4, 1]
    assert cfg(short, long) is None
    first = cfg(short, long, warmup=True)
    assert len(runner.entries) == 2
    assert all(entry.num_segments == 3 for entry in runner.entries.values())
    assert not torch.equal(first[0], first[1])
    assert runner.predict_cfg(image, indexes, indexes, (cache,), False) is None
    torch.testing.assert_close(cfg(long, short), first[::-1], rtol=0, atol=0)
    # Changing the negative prefix alone must leave the positive lane intact.
    changed = cfg(short, [2, 3, 4, 5, 6])
    assert torch.equal(changed[0], first[0])
    assert not torch.equal(changed[1], first[1])
    assert not torch.equal(cfg(short, long, hidden=-image)[0], first[0])
    torch.testing.assert_close(cfg(short, long), first, rtol=0, atol=0)
    assert len(runner.entries) == 2
    again = runner.predict(image, indexes, cache, warmup=False)
    torch.testing.assert_close(again, single, rtol=0, atol=0)

    # A B1 CFG entry cannot serve a pair. Only the positive branch
    # carries per-request positions and can have padding between text and image.
    images = torch.cat((image, -image))
    prompts = [[1, 2, 0], [3, 4, 5]]
    assert cfg(prompts, short, hidden=images) is None
    assert runner.predict_cfg(images, indexes, indexes, (cache, cache), True) is None
    paired = cfg(prompts, short, warmup=True, hidden=images)
    swapped = cfg(prompts[::-1], short, hidden=images.flip(0))
    for original, reordered in zip(paired, swapped):
        torch.testing.assert_close(original.flip(0), reordered, rtol=0, atol=0)
    changed = cfg([[8, 9, 7, 4], [5, 0, 0, 0]], short, hidden=images)
    assert not torch.equal(changed[0], paired[0])
    assert torch.equal(changed[1], paired[1])
    assert len(runner.entries) == 3

    model.model.release_cuda_graphs()
    assert not runner.entries
    assert cfg(short, long) is None
    assert not runner.entries
    assert cfg(prompts, short, hidden=images) is None
