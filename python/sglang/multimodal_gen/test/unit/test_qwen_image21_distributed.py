# SPDX-License-Identifier: Apache-2.0
"""Two-rank TP / spatial-shard checks; ``test_two_ranks`` torchruns this file."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import (
    Qwen3VLConfig as HFQwen3VLConfig,
)

from sglang.multimodal_gen.configs.models.vaes.qwenimage21 import (
    QwenImage21VAEArchConfig,
    QwenImage21VAEConfig,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_sp_group,
    get_tp_group,
    maybe_init_distributed_environment_and_model_parallel,
    use_tensor_parallel_group,
)
from sglang.multimodal_gen.runtime.loader.utils import set_default_torch_dtype
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.encoders.qwen3vl import (
    Qwen3VLForConditionalGeneration,
)
from sglang.multimodal_gen.runtime.models.encoders.qwen3vl_text import (
    Qwen3VLTextModel as SrtQwen3VLTextModel,
)
from sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage21 import (
    AutoencoderKLQwenImage21,
)
from sglang.multimodal_gen.runtime.pipelines_core import Req
from sglang.multimodal_gen.runtime.post_training.weights_updater import (
    _load_weights_into_module,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs, set_global_server_args

_BF16 = torch.bfloat16
_IS_RANK = int(os.environ.get("WORLD_SIZE", "1")) == 2
requires_ranks = pytest.mark.skipif(
    not torch.cuda.is_available() or not _IS_RANK,
    reason="requires two CUDA ranks launched by torchrun",
)


@pytest.mark.skipif(
    _IS_RANK or torch.cuda.device_count() < 2, reason="requires two CUDA GPUs"
)
def test_two_ranks():
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
    cmd += ["--nproc-per-node=2", "-m", "pytest", "-q", __file__]
    subprocess.run(cmd, check=True, timeout=1200)


@pytest.fixture(scope="module")
def distributed():
    args = ServerArgs(
        model_path="Qwen/Qwen-Image-2.1",
        num_gpus=2,
        tp_size=2,
        sp_degree=1,
        attention_backend="torch_sdpa",
    )
    set_global_server_args(args)
    maybe_init_distributed_environment_and_model_parallel(tp_size=2, sp_size=1)
    from sglang.srt.runtime_context import get_context, publish
    from sglang.srt.server_args import ServerArgs as SrtServerArgs

    if get_context()._server_args is None:
        # as the diffusion GPU worker does, for the srt layers it reuses
        publish(
            SrtServerArgs(model_path="dummy", tp_size=2),
            role="diffusion_gpu_worker",
        )
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
    torch.backends.cudnn.allow_tf32 = cudnn_tf32


def _encoder_config(attention_bias=False, vocab_size=32, **kwargs):
    arch = HFQwen3VLConfig(
        text_config=dict(
            attention_bias=attention_bias,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=vocab_size,
            pad_token_id=0,
            rope_scaling=dict(rope_type="default", mrope_section=[2, 3, 3]),
        ),
        vision_config=dict(
            hidden_size=32,
            intermediate_size=64,
            depth=2,
            num_heads=4,
            patch_size=2,
            temporal_patch_size=1,
            in_channels=3,
            num_position_embeddings=16,
            spatial_merge_size=2,
            out_hidden_size=64,
            deepstack_visual_indexes=[],
        ),
        image_token_id=8,
        video_token_id=9,
        vision_start_token_id=7,
        vision_end_token_id=6,
        **kwargs,
    )
    arch._fsdp_shard_conditions = []
    arch.stacked_params_mapping = []
    return SimpleNamespace(arch_config=arch, quant_config=None)


def _reference_encoder(config):
    """A one-rank encoder with random weights, identical on both ranks."""
    torch.manual_seed(42)
    # BF16, the precision the text encoder serves at (srt's Qwen3 layers)
    with use_tensor_parallel_group(get_sp_group()), set_default_torch_dtype(_BF16):
        reference = Qwen3VLForConditionalGeneration(config).cuda().eval()
        for param in reference.parameters():
            torch.nn.init.normal_(param, std=0.02)
    reference.bind_encoder_tp_group(get_sp_group())
    return reference


def _tp_encoder(config, whole_table=False):
    with use_tensor_parallel_group(get_tp_group()), set_default_torch_dtype(_BF16):
        model = Qwen3VLForConditionalGeneration(config)
        if whole_table:
            # as the loader does for a layerwise-offloaded encoder
            for module in model.modules():
                if hasattr(module, "keep_whole_embedding"):
                    module.keep_whole_embedding()
        model = model.cuda().eval()
    model.bind_encoder_tp_group(get_tp_group())
    return model


def _checkpoint(reference, text_config):
    """The reference's weights in the Hugging Face layout: separate projections
    and the unpadded vocabulary."""
    q = text_config.num_attention_heads * text_config.head_dim
    kv = text_config.num_key_value_heads * text_config.head_dim
    checkpoint = {}
    for name, tensor in reference.state_dict().items():
        if name.endswith("embed_tokens.weight"):
            tensor = tensor[: text_config.vocab_size]
        if "language_model" in name and ".qkv_proj." in name:
            for part, piece in zip("qkv", tensor.split([q, kv, kv])):
                checkpoint[name.replace(".qkv_proj.", f".{part}_proj.")] = piece
        elif "language_model" in name and ".gate_up_proj." in name:
            for part, piece in zip(("gate", "up"), tensor.chunk(2)):
                checkpoint[name.replace(".gate_up_proj.", f".{part}_proj.")] = piece
        else:
            checkpoint[name] = tensor
    return checkpoint


def _text_inputs(tokens):
    return dict(
        input_ids=torch.tensor([tokens], device="cuda"),
        attention_mask=torch.ones(1, len(tokens), device="cuda", dtype=torch.long),
        output_hidden_states=True,
        use_cache=False,
        logits_to_keep=1,
    )


@requires_ranks
@pytest.mark.usefixtures("distributed")
@pytest.mark.parametrize("edit", [False, True])
@torch.no_grad()
def test_encoder_tp_shards_weights_and_preserves_conditioning(edit):
    config = _encoder_config()
    reference = _reference_encoder(config)
    model = _tp_encoder(config)
    vocab_size = config.arch_config.text_config.vocab_size
    model.load_weights(
        # srt's vocab-parallel table pads its rows; a checkpoint holds the vocabulary
        (name, tensor[:vocab_size] if name.endswith("embed_tokens.weight") else tensor)
        for name, tensor in reference.state_dict().items()
    )
    language_model = model.model.language_model
    for layer in language_model.layers:
        # this rank's q (2 heads), k and v (1 head each) of 16, and gate and up halves
        if isinstance(language_model, SrtQwen3VLTextModel):
            assert layer.self_attn.qkv_proj.weight.shape == (64, 64)
            assert layer.mlp.gate_up_proj.weight.shape == (128, 64)
        else:
            # off CUDA the in-tree stack keeps the checkpoint's projections
            assert layer.self_attn.q_proj.weight.shape == (32, 64)
            assert layer.self_attn.k_proj.weight.shape == (16, 64)
            assert layer.mlp.gate_proj.weight.shape == (64, 64)
    tokens = [1, 7, 8, 8, 8, 8, 6, 3] if edit else [1, 2, 3, 4]
    inputs = _text_inputs(tokens)
    if edit:
        inputs.update(
            pixel_values=torch.randn(16, 12, device="cuda", dtype=_BF16),
            image_grid_thw=torch.tensor([[1, 4, 4]], device="cuda"),
        )
    with set_forward_context(
        current_timestep=None, attn_metadata=None, forward_batch=Req(prompt="test")
    ):
        expected = reference(**inputs).hidden_states[-1].float()
        actual = model(**inputs).hidden_states[-1].float()
    # TP 2 against TP 1: BF16 rounding of differently ordered reductions
    assert (actual - expected).norm() / expected.norm() < 1e-2


_TEXT = "model.language_model."
_Q = f"{_TEXT}layers.0.self_attn.q_proj.weight"


def _update(case, old):
    """The checkpoint after an update, and the tensors the update sends."""
    torch.manual_seed(7)
    new, sent = dict(old), {}
    if case == "packed":
        # one full-width tensor for the fused projection, split by the TP loader
        new[_Q] = torch.randn_like(old[_Q]) * 0.02
        k, v = (old[_Q.replace(".q_proj.", f".{part}_proj.")] for part in "kv")
        sent[_Q.replace(".q_proj.", ".qkv_proj.")] = torch.cat([new[_Q], k, v])
        return new, sent
    names = {
        # k_proj and v_proj stay out of the update and must survive it
        "split": (_Q, f"{_TEXT}layers.1.mlp.gate_proj.weight"),
        "parked": (_Q, f"{_TEXT}layers.1.mlp.gate_proj.weight", f"{_TEXT}norm.weight"),
        "bias": (_Q.replace(".weight", ".bias"),),
        "tied": (f"{_TEXT}embed_tokens.weight",),
    }[case]
    for name in names:
        sent[name] = new[name] = torch.randn_like(old[name]) * 0.02
    return new, sent


def _changed(case, live):
    fused = isinstance(live.model.language_model, SrtQwen3VLTextModel)
    qkv = "qkv_proj" if fused else "q_proj"
    split = {
        f"{_TEXT}layers.0.self_attn.{qkv}.weight",
        f"{_TEXT}layers.1.mlp.{'gate_up_proj' if fused else 'gate_proj'}.weight",
    }
    if case == "tied":
        table = live.model.get_input_embeddings()
        # srt's padded table may leave this rank only padding rows; the in-tree
        # one is whole on every rank
        shard = getattr(table, "shard_indices", None)
        changed = {f"{_TEXT}embed_tokens.weight"}
        if shard is not None and not shard.num_org_elements:
            changed = set()
        if live._lm_head_from_embedding:
            changed.add("lm_head.weight")
        return changed
    return {
        "split": split,
        "parked": split | {f"{_TEXT}norm.weight"},
        "packed": {f"{_TEXT}layers.0.self_attn.qkv_proj.weight"},
        "bias": {f"{_TEXT}layers.0.self_attn.{qkv}.bias"},
    }[case]


def _offload(model, config):
    from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
        LayerwiseOffloadManager,
    )

    manager = LayerwiseOffloadManager(
        model,
        layers_attr_str="model.language_model.layers",
        num_layers=config.arch_config.text_config.num_hidden_layers,
        enabled=True,
        pin_cpu_memory=False,
    )
    model.layerwise_offload_managers = [manager]
    torch.cuda.synchronize()
    return manager


def _weights(model, manager=None):
    """Every parameter's real value; an offloaded one's is in its host buffer."""
    weights = {name: param.cpu() for name, param in model.named_parameters()}
    if manager is not None:
        weights.update((name, w.cpu()) for name, w in manager.iter_cpu_weights())
    return weights


@requires_ranks
@pytest.mark.usefixtures("distributed")
@pytest.mark.parametrize("offloaded", [False, True])
@pytest.mark.parametrize("case", ["split", "packed", "bias", "tied", "parked"])
@torch.no_grad()
def test_live_update_matches_a_fresh_load(case, offloaded):
    if case == "parked" and not offloaded:
        pytest.skip("only a layerwise-offloaded encoder parks its other weights")
    config = _encoder_config(
        attention_bias=case == "bias", tie_word_embeddings=case == "tied"
    )
    old = _checkpoint(_reference_encoder(config), config.arch_config.text_config)
    if case == "tied":
        # a tied checkpoint may leave the head out
        old.pop("lm_head.weight", None)
    live = _tp_encoder(config)
    live.load_weights(old.items())
    if case == "packed" and not isinstance(
        live.model.language_model, SrtQwen3VLTextModel
    ):
        pytest.skip("the in-tree stack has no fused projection")
    new, sent = _update(case, old)
    before = _weights(live)

    manager = _offload(live, config) if offloaded else None
    try:
        if case == "parked":
            live.park_non_layer_weights(force=True)
        _load_weights_into_module(live, iter(sent.items()))
        if case == "parked":
            live.restore_non_layer_weights()
        actual = _weights(live, manager)
    finally:
        if manager is not None:
            manager.release_all()
            torch.cuda.synchronize()

    fresh = _tp_encoder(config)
    fresh.load_weights(new.items())
    expected = _weights(fresh)
    assert actual.keys() == expected.keys()
    for name, want in expected.items():
        assert torch.equal(actual[name], want), name
    changed = {name for name, w in expected.items() if not torch.equal(w, before[name])}
    assert changed == _changed(case, live)
    if not offloaded:
        inputs = _text_inputs([1, 2, 3, 4])
        with set_forward_context(
            current_timestep=None, attn_metadata=None, forward_batch=Req(prompt="test")
        ):
            assert torch.equal(live(**inputs).logits, fresh(**inputs).logits)


@requires_ranks
@pytest.mark.usefixtures("distributed")
@pytest.mark.parametrize("offloaded", [False, True])
@torch.no_grad()
def test_live_update_that_fails_writes_nothing(offloaded):
    config = _encoder_config()
    old = _checkpoint(_reference_encoder(config), config.arch_config.text_config)
    live = _tp_encoder(config)
    live.load_weights(old.items())
    before = _weights(live)
    o_proj = f"{_TEXT}layers.0.self_attn.o_proj.weight"
    own_shape = before[o_proj].shape
    manager = _offload(live, config) if offloaded else None
    gate = f"{_TEXT}layers.1.mlp.gate_proj.weight"
    try:
        # the first tensor is valid, the second has the wrong shape
        update = [(_Q, old[_Q] + 1), (gate, old[gate][:, :-1])]
        with pytest.raises(Exception):
            _load_weights_into_module(live, iter(update))
        # or this rank's own value of a parameter, in a dtype it cannot take
        update = [(_Q, old[_Q] + 1), (o_proj, torch.ones(own_shape, dtype=torch.int32))]
        with pytest.raises(ValueError):
            _load_weights_into_module(live, iter(update))
        after = _weights(live, manager)
        for name, value in before.items():
            assert torch.equal(after[name], value), name
        # a tensor with no parameter is skipped, as the updater always did
        unread = f"{_TEXT}layers.9.mlp.down_proj.weight"
        _load_weights_into_module(live, iter([(_Q, old[_Q] + 1), (unread, old[gate])]))
        after = _weights(live, manager)
    finally:
        if manager is not None:
            manager.release_all()
            torch.cuda.synchronize()
    fused = isinstance(live.model.language_model, SrtQwen3VLTextModel)
    changed = {
        name for name, value in before.items() if not torch.equal(after[name], value)
    }
    assert changed == {_Q.replace(".q_proj.", ".qkv_proj.") if fused else _Q}


@requires_ranks
@pytest.mark.usefixtures("distributed")
@pytest.mark.parametrize("offloaded", [False, True])
@pytest.mark.parametrize("dtype", [_BF16, torch.float32])
@torch.no_grad()
def test_live_update_copies_each_ranks_own_tensors(offloaded, dtype):
    # an update may send each rank its own values, named as its parameters;
    # an FP32 one is rounded to the BF16 parameter once, as a fresh load does
    config = _encoder_config()
    old = _checkpoint(_reference_encoder(config), config.arch_config.text_config)
    torch.manual_seed(11)
    new = {name: torch.randn_like(tensor) * 0.02 for name, tensor in old.items()}
    live, source = _tp_encoder(config), _tp_encoder(config)
    live.load_weights(old.items())
    source.load_weights(new.items())
    fused = isinstance(live.model.language_model, SrtQwen3VLTextModel)
    names = {
        f"{_TEXT}layers.0.self_attn.{'qkv_proj' if fused else 'q_proj'}.weight",
        f"{_TEXT}layers.0.self_attn.o_proj.weight",
        f"{_TEXT}layers.1.mlp.{'gate_up_proj' if fused else 'gate_proj'}.weight",
        f"{_TEXT}norm.weight",
        "lm_head.weight",
    }
    params = dict(source.named_parameters())
    sent = {name: params[name].detach().to(dtype) * 1.001 for name in sorted(names)}
    before = _weights(live)
    manager = _offload(live, config) if offloaded else None
    try:
        _load_weights_into_module(live, iter(sent.items()))
        after = _weights(live, manager)
    finally:
        if manager is not None:
            manager.release_all()
            torch.cuda.synchronize()
    for name, value in sent.items():
        assert torch.equal(after[name], value.to(_BF16).cpu()), name
    changed = {
        name for name, value in before.items() if not torch.equal(after[name], value)
    }
    assert changed == names


@requires_ranks
@pytest.mark.usefixtures("distributed")
@torch.no_grad()
def test_live_update_rejects_a_table_shard_whose_head_needs_the_whole_table():
    # 96 rows pad to 128: a rank holds 64, unlike the checkpoint's table
    config = _encoder_config(tie_word_embeddings=True, vocab_size=96)
    old = _checkpoint(_reference_encoder(config), config.arch_config.text_config)
    old.pop("lm_head.weight", None)
    live = _tp_encoder(config)
    if not live._lm_head_from_embedding:
        pytest.skip("the in-tree stack shares one whole table with the head")
    live.load_weights(old.items())
    table = f"{_TEXT}embed_tokens.weight"
    shard = dict(live.named_parameters())[table].detach() + 1
    before = _weights(live)
    with pytest.raises(Exception):
        _load_weights_into_module(live, iter([(table, shard)]))
    after = _weights(live)
    for name, value in before.items():
        assert torch.equal(after[name], value), name


@requires_ranks
@pytest.mark.usefixtures("distributed")
@pytest.mark.parametrize("whole_table", [False, True])
@torch.no_grad()
def test_tied_head_loads_from_the_table_without_its_checkpoint_key(whole_table):
    config = _encoder_config(tie_word_embeddings=True)
    checkpoint = _checkpoint(_reference_encoder(config), config.arch_config.text_config)
    checkpoint.pop("lm_head.weight", None)
    model = _tp_encoder(config, whole_table=whole_table)
    loaded = model.load_weights(checkpoint.items())
    assert {name for name, _ in model.named_parameters()} <= loaded
    # the whole vocabulary on every rank
    table = checkpoint["model.language_model.embed_tokens.weight"]
    assert torch.equal(model.lm_head.weight, table)


@requires_ranks
@pytest.mark.usefixtures("distributed")
@pytest.mark.parametrize("height", [4, 5])
@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@torch.no_grad()
def test_vae_spatial_shard_matches_full_decode(height, residual, dtype):
    arch = QwenImage21VAEArchConfig(
        base_dim=4,
        decoder_base_dim=4,
        z_dim=4,
        dim_mult=(1, 2, 4, 4, 4),
        num_res_blocks=1,
        temperal_downsample=(False, True, True, True),
        is_residual=residual,
    )
    torch.manual_seed(42)
    reference = (
        AutoencoderKLQwenImage21(
            QwenImage21VAEConfig(arch_config=arch, load_encoder=False)
        )
        .cuda()
        .eval()
    )
    parallel = (
        AutoencoderKLQwenImage21(
            QwenImage21VAEConfig(
                arch_config=arch,
                load_encoder=False,
                parallel_decode_mode="spatial_shard",
            )
        )
        .cuda()
        .eval()
    )
    parallel.load_state_dict(reference.state_dict())
    assert parallel.spatial_parallel
    z = torch.randn(1, 4, 1, height, 4, device="cuda")
    torch.distributed.broadcast(z, src=0)
    expected = reference.to(dtype).decode(z.to(dtype))
    actual = parallel.to(dtype).decode(z.to(dtype))
    assert actual.shape == expected.shape == (1, 4, 1, height * 16, 64)
    # full and sharded convolutions select different FP32 reduction kernels
    tolerance = 1e-10 if dtype == torch.float64 else 1e-4
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
