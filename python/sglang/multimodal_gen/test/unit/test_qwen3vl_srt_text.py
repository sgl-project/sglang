"""The srt-backed Qwen3-VL text model against the in-tree reference stack.

``test_two_ranks`` torchruns this file for the tensor-parallel case.
"""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import (
    Qwen3VLConfig,
    Qwen3VLTextConfig,
)

from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_tp_group,
    maybe_init_distributed_environment_and_model_parallel,
    use_tensor_parallel_group,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.encoders import qwen3vl as reference
from sglang.multimodal_gen.runtime.models.encoders.qwen3vl_text import (
    Qwen3VLTextModel,
)

_TWO_RANKS = int(os.environ.get("WORLD_SIZE", "1")) == 2
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
single_rank = pytest.mark.skipif(_TWO_RANKS, reason="single-rank case")
two_ranks = pytest.mark.skipif(not _TWO_RANKS, reason="launched by test_two_ranks")


def _text_config(num_layers=3, mrope_interleaved=True):
    rope = {
        "rope_type": "default",
        "rope_theta": 5_000_000.0,
        "mrope_section": [4, 6, 6],
    }
    if mrope_interleaved is not None:
        rope["mrope_interleaved"] = mrope_interleaved
    return Qwen3VLTextConfig(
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
    )


def _relative_error(actual, expected):
    actual, expected = actual.float(), expected.float()
    return ((actual - expected).norm() / expected.norm()).item()


def _models(config, deepstack_layers):
    """The replicated reference stack, and the srt-backed model built in the
    current TP group and loaded from the reference's checkpoint names."""
    torch.manual_seed(0)
    ref = reference.Qwen3VLTextModel(config).cuda().to(torch.bfloat16)
    for param in ref.parameters():
        param.data.normal_(0, 0.05)
    model = Qwen3VLTextModel(config, deepstack_visual_indexes=range(deepstack_layers))
    model.cuda().to(torch.bfloat16)
    model.load_weights(ref.state_dict().items())
    return ref, model


def _inputs(config, batch=2, seq_len=37, deepstack_layers=2):
    gen = torch.Generator(device="cuda").manual_seed(1)
    embeds = torch.randn(
        batch, seq_len, config.hidden_size, generator=gen, device="cuda"
    ).to(torch.bfloat16)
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
        ).to(torch.bfloat16)
        for _ in range(deepstack_layers)
    ]
    return embeds, position_ids, mask, deepstack


def _check_against_reference(output_hidden_states, config=None):
    config = config or _text_config()
    ref, model = _models(config, deepstack_layers=2)
    embeds, position_ids, mask, deepstack = _inputs(config)
    kwargs = dict(
        inputs_embeds=embeds,
        position_ids=position_ids,
        visual_pos_masks=mask,
        deepstack_visual_embeds=deepstack,
        output_hidden_states=output_hidden_states,
        return_dict=True,
    )
    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        expected = ref(**{**kwargs, "inputs_embeds": embeds.clone()}, use_cache=False)
        actual = model(**kwargs)

    assert _relative_error(actual.last_hidden_state, expected.last_hidden_state) < 1e-2
    if output_hidden_states:
        assert len(actual.hidden_states) == len(expected.hidden_states)
        for got, want in zip(actual.hidden_states, expected.hidden_states):
            assert _relative_error(got, want) < 1e-2
    else:
        assert actual.hidden_states is None


@single_rank
@pytest.mark.usefixtures("srt_runtime")
@pytest.mark.parametrize("output_hidden_states", [False, True])
def test_srt_text_model_matches_reference(output_hidden_states):
    _check_against_reference(output_hidden_states)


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
def test_mrope_stays_interleaved_without_the_config_key():
    # Qwen-Image-2.1's text config names the M-RoPE sections only
    config = _text_config(mrope_interleaved=None)
    ref, model = _models(config, deepstack_layers=0)
    # a 6x6 image grid after four text tokens: the three axes differ per token
    h, w = torch.arange(6).repeat_interleave(6), torch.arange(6).repeat(6)
    positions = (torch.stack([torch.zeros(36).long(), h, w]) + 4).cuda()
    gen = torch.Generator(device="cuda").manual_seed(2)
    q, k = (
        torch.randn(36, heads * config.head_dim, generator=gen, device="cuda")
        for heads in (config.num_attention_heads, config.num_key_value_heads)
    )
    q, k = q.to(torch.bfloat16), k.to(torch.bfloat16)
    expected = ref.layers[0].self_attn.rotary_emb.forward_native(
        positions, q.clone(), k.clone()
    )
    actual = model.layers[0].self_attn.rotary_emb(positions, q.clone(), k.clone())
    for got, want in zip(actual, expected):
        assert _relative_error(got, want) < 1e-2
    _check_against_reference(output_hidden_states=False, config=config)


@single_rank
@pytest.mark.usefixtures("srt_runtime")
def test_fused_weight_counts_as_loaded_only_with_all_its_shards():
    config = _text_config(1)
    ref, model = _models(config, deepstack_layers=0)
    names = {name for name, _ in model.named_parameters()}
    missing = ("layers.0.self_attn.k_proj.weight", "layers.0.mlp.up_proj.weight")
    partial = Qwen3VLTextModel(config).cuda().to(torch.bfloat16)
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
    packed = Qwen3VLTextModel(config).cuda().to(torch.bfloat16)
    assert packed.load_weights(model.named_parameters()) == names
    for (name, got), (_, want) in zip(
        packed.named_parameters(), model.named_parameters()
    ):
        assert torch.equal(got, want), name


def _encoder(config):
    """A Qwen3-VL encoder whose language model is built from ``config``."""
    from sglang.multimodal_gen.runtime.loader.utils import set_default_torch_dtype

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
        model = reference.Qwen3VLForConditionalGeneration(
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
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
        _load_weights_into_module,
    )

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
    _check_against_reference(output_hidden_states)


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
    from sglang.multimodal_gen.runtime.models.encoders.minimax_h3_qwen3vl import (
        MiniMaxH3Qwen3VLEncoder,
    )

    config = _text_config(1)
    # the same table and ids on both ranks
    gen = torch.Generator().manual_seed(3)
    table = torch.randn(config.vocab_size, config.hidden_size, generator=gen)
    table = table.to(torch.bfloat16)
    text = Qwen3VLTextModel(config).to(torch.bfloat16)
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
