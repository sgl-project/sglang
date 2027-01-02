"""Config, checkpoint loading, logits, vision, and multimodal serving."""

import base64
import copy
import hashlib
import io
import itertools
import json
import sys
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load, save
from torch import nn

from sglang.srt.configs.inkling2 import Inkling2ModelConfig
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.environ import envs
from sglang.srt.layers import logits_processor as logits_module
from sglang.srt.layers.logits_processor import LogitsMetadata
from sglang.srt.layers.quantization.inkling2 import Inkling2QuantConfig
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_loader.loader import PreshardedModelLoader
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models.inkling2 import (
    Inkling2ForConditionalGeneration,
    Inkling2LogitsProcessor,
)
from sglang.srt.models.inkling2_vision import Inkling2VisionEncoder
from sglang.srt.models.inkling_common import inkling2_expert_placement as placement
from sglang.srt.models.inkling_common import inkling2_moe as moe
from sglang.srt.models.inkling_common.inkling2_attn import (
    SLICED_QKVR_MIN_TOKENS,
    AttentionSources,
    Inkling2Attention,
)
from sglang.srt.multimodal.inkling2 import Inkling2ImageProcessor
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.parser.inkling_renderer import render_inkling_messages
from sglang.srt.parser.inkling_tokenizer import IMAGE_TOKEN_ID
from sglang.srt.runtime_context import (
    SpawnRanks,
    get_context,
    override_platform,
    reset_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.device import is_host_cpu_arm64
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.inkling2_test_utils import precision_group
from sglang.test.inkling_mxfp8_utils import build_mxfp8_decode_prologue as build
from sglang.test.parallel_groups import publish

register_cuda_ci(est_time=37, stage="base-c", runner_config="4-gpu-gb300")


def test_loop_sharing_preserves_step_and_convolution_order():
    config = Inkling2ModelConfig(
        num_hidden_layers=4,
        local_layer_ids=[1],
        n_layers_per_attn_res_block=1,
        loop_config=dict(
            core_start=1, core_end=3, num_passes=2, gate_rank=1, is_varloop=True
        ),
    )
    for share in (False, True):
        config.configure_loop(num_passes=3, share_cache=share)
        plan = config.loop_plan
        steps = (
            *plan.prelude,
            *plan.passes[0],
            *plan.passes[1],
            *plan.passes[2],
            *plan.coda,
        )
        assert [step.step_id for step in steps] == list(range(8))
        physical = [0, 1, 2, 1, 2, 1, 2, 3]
        assert [step.layer_id for step in steps] == physical
        conv = [0, 1, 2, 4, 5, 6, 7, 3]
        assert [
            config.conv_layer_id(step.layer_id, step.pass_idx) for step in steps
        ] == conv
        kv = [config.cache_layer_id(step.layer_id, step.pass_idx) for step in steps]
        assert kv == (physical if share else conv)
        assert config.num_attention_layers == len(set(kv))
        assert [config.hybrid_layer_pattern[i] for i in kv] == [
            int(i == 1) for i in physical
        ]


# The released checkpoint's config.json.
_RELEASE_CONFIG = {
    "architectures": ["Inkling2ForConditionalGeneration"],
    "model_type": "inkling2",
    "eos_token_id": 200006,
    "text_config": {
        "model_max_length": 1048576,
        "torch_dtype": "bfloat16",
        "hidden_size": 4608,
        "num_hidden_layers": 48,
        "vocab_size": 201024,
        "num_attention_heads": 48,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "d_rel": 16,
        "rel_extent": 1024,
        "q_bias": False,
        "o_bias": False,
        "log_scaling_n_floor": 128000,
        "log_scaling_alpha": 0.1,
        "rms_norm_eps": 1e-06,
        "pre_norm_pre_affine": False,
        "final_norm_pre_affine": False,
        "use_value_norm_no_gamma": True,
        "qk_l2_clip_threshold": 22.627416997969522,
        "rel_l2_clip_threshold": 8.0,
        "local_layer_ids": [
            0,
            1,
            2,
            3,
            4,
            6,
            7,
            8,
            9,
            10,
            12,
            13,
            14,
            15,
            16,
            18,
            19,
            20,
            21,
            22,
            24,
            25,
            26,
            27,
            28,
            30,
            31,
            32,
            33,
            34,
            36,
            37,
            38,
            39,
            40,
            42,
            43,
            44,
            45,
            46,
        ],
        "sconv_kernel_size": 4,
        "unpadded_vocab_size": 200058,
        "final_logit_softcapping": 30.0,
        "swa_head_dim": 128,
        "swa_num_attention_heads": 48,
        "swa_num_key_value_heads": 8,
        "sliding_window_size": 1024,
        "n_layers_per_attn_res_block": 6,
        "attn_res_normalize_values": True,
        "n_routed_experts": 384,
        "num_experts_per_tok": 8,
        "n_shared_experts": 0,
        "intermediate_size": 2304,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "use_gate_bias": True,
    },
    "vision_config": {
        "temporal_patch_size": 2,
        "native_patch_size": 20,
        "adapter_merge_size": 2,
        "projection_hidden_dim": 4096,
        "projector_bias": False,
        "hidden_size": 1024,
        "num_hidden_layers": 23,
        "num_attention_heads": 16,
        "mlp_ratio": 4.0,
        "posemb_grid_size": 32,
        "layer_norm_eps": 1e-05,
    },
    "mtp_config": {
        "hidden_size": 4608,
        "num_hidden_layers": 5,
        "num_attention_heads": 48,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 18432,
        "max_position_embeddings": 1048576,
        "torch_dtype": "bfloat16",
        "q_bias": False,
        "o_bias": False,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000.0,
        "local_layer_ids": [0, 1, 3, 4],
        "sliding_window_size": 1024,
        "block_size": 8,
        "markov_rank": 256,
        "markov_head_type": "rnn_hidden",
        "target_layer_ids": [5, 11, 17, 23, 29, 35, 41, 48],
    },
}


@pytest.fixture
def release_config():
    return copy.deepcopy(_RELEASE_CONFIG)


def _target(
    monkeypatch,
    tp_size=1,
    tp_rank=0,
    precision=("mxfp8", "mxfp8"),
    ep_size=1,
    ep_rank=0,
    expert_slots=None,
):
    monkeypatch.setattr(
        moe,
        "get_parallel",
        lambda: SimpleNamespace(
            moe_tp_rank=tp_rank,
            moe_tp_size=tp_size,
            moe_ep_rank=ep_rank,
            moe_ep_size=ep_size,
        ),
    )
    monkeypatch.setattr(moe.Inkling2Experts, "prepare_routed_exchange", lambda _: None)
    names = [f"model.llm.layers.0.mlp.experts.{name}_weight" for name in ("w13", "w2")]
    precision = Inkling2QuantConfig(
        dict(
            quant_method="inkling2",
            model=dict(
                parameter_groups=[
                    precision_group(precision[i % 2], [name])
                    for i, name in enumerate(names)
                ]
            ),
        )
    )
    config = SimpleNamespace(
        intermediate_size=128,
        hidden_size=64,
        mlp_gate_softcap=0,
        mlp_up_softcap=0,
        num_experts_per_tok=2,
        route_scale=8.0,
    )
    target = Inkling2ForConditionalGeneration.__new__(Inkling2ForConditionalGeneration)
    nn.Module.__init__(target)
    target.visual, target.quant_config = None, precision
    target.eplb_by_model, target.expert_placement = False, None
    target.llm = nn.Module()
    layer = nn.Module()
    layer.mlp = nn.Module()
    target.llm.layers = nn.ModuleList([layer])
    with set_default_torch_dtype(torch.bfloat16):
        layer.mlp.experts = moe.Inkling2Experts(
            config,
            4,
            "model.llm.layers.0.mlp.experts.",
            precision,
            expert_slots=expert_slots,
        )
    return target


def _weights(target):
    generator = torch.Generator().manual_seed(91)
    weights = {}
    for name in sorted(
        target.quant_config.mxfp8_weights | target.quant_config.nvfp4_weights
    ):
        experts = 4
        shape = (experts, 256, 64) if "w13" in name else (experts, 64, 128)
        if name in target.quant_config.nvfp4_weights:
            weights[name] = torch.randint(
                0,
                256,
                (*shape[:-1], shape[-1] // 2),
                dtype=torch.uint8,
                generator=generator,
            )
            weights[name + "_scale"] = torch.rand(
                *shape[:-1], shape[-1] // 16, generator=generator
            ).to(torch.float8_e4m3fn)
            weights[name + "_amax"] = torch.rand(experts, generator=generator)
            weights[name + "_outer_scale_denominator"] = torch.tensor([2688.0])
            continue
        weights[name] = torch.randn(shape, generator=generator).to(torch.float8_e4m3fn)
        weights[name + "_scale"] = torch.randint(
            120,
            130,
            (*shape[:-1], shape[-1] // 32),
            dtype=torch.uint8,
            generator=generator,
        )
    return weights


@pytest.mark.parametrize("scales_first", [False, True])
@pytest.mark.parametrize(
    "precision,tp_size,ep_size",
    [
        (("mxfp8", "mxfp8"), 1, 1),
        (("mxfp8", "mxfp8"), 2, 1),
        (("mxfp8", "mxfp8"), 4, 1),
        (("mxfp8", "mxfp8"), 1, 2),
        (("mxfp8", "mxfp8"), 1, 4),
        (("nvfp4", "nvfp4"), 1, 1),
        (("nvfp4", "nvfp4"), 1, 2),
        (("nvfp4", "nvfp4"), 1, 4),
        (("nvfp4", "mxfp8"), 1, 1),
        (("nvfp4", "mxfp8"), 1, 2),
        (("nvfp4", "mxfp8"), 1, 4),
    ],
)
def test_packed_checkpoint_loads_bitwise_without_requantizing(
    monkeypatch, tp_size, ep_size, scales_first, precision
):
    # Under EP, also load a placement that moves every expert to another slot.
    placements = [None] if ep_size == 1 else [None, torch.tensor([2, 0, 3, 1])]
    for slots, rank in itertools.product(placements, range(max(tp_size, ep_size))):
        target = _target(
            monkeypatch,
            tp_size=tp_size,
            tp_rank=rank if tp_size > 1 else 0,
            ep_size=ep_size,
            ep_rank=rank if ep_size > 1 else 0,
            precision=precision,
            expert_slots=slots,
        )
        weights = load(save(_weights(target)))
        weights = sorted(
            weights.items(), key=lambda item: ("_weight_" in item[0]) != scales_first
        )
        loaded = target.load_weights(weights)
        assert loaded == set(dict(target.named_parameters()))
        for name, value in weights:
            leaf = name.rsplit(".", 1)[1].replace("_weight_", "_")
            actual = getattr(target.llm.layers[0].mlp.experts, leaf)
            expected = value
            if ep_size > 1 and not leaf.endswith("outer_scale_denominator"):
                expected = (
                    value.chunk(ep_size, dim=0)[rank]
                    if slots is None
                    else value[slots.chunk(ep_size)[rank]]
                )
            if tp_size > 1 and value.ndim == 3:
                expected = value.chunk(tp_size, dim=1 if leaf.startswith("w13") else 2)[
                    rank
                ]
            assert actual.dtype == value.dtype
            assert torch.equal(
                actual.view(torch.uint8), expected.contiguous().view(torch.uint8)
            )


def test_mega_nvfp4_padding_matches_padded_checkpoint():
    """Intermediate 1152 runs NVFP4 MegaMoE at 1280: zero gate/up rows, zero w2
    columns and zero scales, laid out as if the checkpoint were 1280 wide."""
    from sglang.srt.layers.quantization.utils import swizzle_blockscale

    E, H, I, pad = 2, 256, 1152, 128
    gen = torch.Generator().manual_seed(0)

    def rand(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=gen)

    w13, w2 = rand(E, 2 * I, H // 2), rand(E, H, I // 2)
    s13, s2 = rand(E, 2 * I, H // 16), rand(E, H, I // 16)
    experts = moe.Inkling2Experts.__new__(moe.Inkling2Experts)
    nn.Module.__init__(experts)
    experts.w13_weight, experts.w2_weight = w13, w2
    experts.w13_scale = swizzle_blockscale(s13).flatten(1)
    experts.w2_scale = swizzle_blockscale(s2).flatten(1)
    experts._mega_padded = None
    experts._empty_weight = lambda shape, dtype: torch.empty(shape, dtype=dtype)
    pad_rows = torch.nn.functional.pad
    expected = (
        pad_rows(w13, (0, 0, 0, 2 * pad)),
        swizzle_blockscale(pad_rows(s13, (0, 0, 0, 2 * pad))).flatten(1),
        pad_rows(w2, (0, pad // 2)),
        swizzle_blockscale(pad_rows(s2, (0, pad // 16))).flatten(1),
    )
    first = experts._mega_nvfp4_weights()
    for got, want in zip(first, expected):
        assert torch.equal(got, want)
    # A reload rewrites the same storage (captured graphs hold the addresses).
    experts.w2_weight.zero_()
    again = experts._mega_nvfp4_weights()
    assert [t.data_ptr() for t in again] == [t.data_ptr() for t in first]
    assert not again[2].any()


@pytest.fixture
def logits_runtime(monkeypatch):
    monkeypatch.setattr(logits_module, "lm_head_vp_group", lambda: None)
    monkeypatch.setattr(
        logits_module,
        "get_parallel",
        lambda: SimpleNamespace(
            enable_dp_lm_head=False,
            enable_tp_lm_head_all_to_all=False,
            tp_size=1,
            attn_dp_size=1,
        ),
    )

    monkeypatch.setattr(
        logits_module,
        "get_exec",
        lambda: SimpleNamespace(
            features=SimpleNamespace(
                enable_fp32_lm_head=False,
                enable_mis=False,
                aux_hidden_state_capture=None,
                return_aux_hidden_state_layer_ids=None,
            ),
            deterministic=SimpleNamespace(rl_on_policy_target=None),
        ),
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("buffered", [False, True])
@pytest.mark.parametrize("vocab,padded", [(6, 8), (200058, 201024)])
def test_logits_preserve_padding_for_normalization(
    logits_runtime, device, buffered, vocab, padded
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    config = Inkling2ModelConfig(
        vocab_size=vocab, padded_vocab_size=padded, final_logit_softcapping=None
    )
    processor = Inkling2LogitsProcessor(config)
    generator = torch.Generator().manual_seed(7)
    hidden = torch.randn(2, 4, generator=generator).to(device)
    # Served weights never require grad; out= matmuls reject ones that do.
    head = torch.nn.Linear(4, padded, bias=False, device=device).requires_grad_(False)
    head.weight.data.copy_(torch.randn(padded, 4, generator=generator).to(device))
    buffer = torch.empty(2, padded, device=device) if buffered else None
    metadata = LogitsMetadata(
        forward_mode=ForwardMode.DECODE, next_token_logits_buffer=buffer
    )
    output = processor(
        torch.zeros(2, dtype=torch.long, device=device), hidden, head, metadata
    )
    expected = hidden @ head.weight.T
    expected[:, vocab:] = float("-inf")
    assert output.next_token_logits.shape == (2, padded)
    assert torch.equal(
        output.next_token_logits.view(torch.uint8), expected.view(torch.uint8)
    )
    if buffered:
        assert output.next_token_logits.data_ptr() == buffer.data_ptr()
    expected_logprobs = torch.log_softmax(expected, dim=-1)
    actual_logprobs = torch.log_softmax(output.next_token_logits, dim=-1)
    assert torch.equal(
        actual_logprobs.view(torch.uint8), expected_logprobs.view(torch.uint8)
    )
    assert (output.next_token_logits.argmax(-1) < vocab).all()
    assert config.vocab_size == vocab
    assert processor.input_logprob_processor.vocab_size == padded


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("softcap", [None, 15.0])
def test_mtp_masks_padding_after_softcap(softcap):
    from sglang.kernels.ops.speculative.dspark.markov_sample import MarkovSampleStep

    base = torch.tensor(
        [[0.0, 1, 2, 3, 4, 5, 1000, 1000]], device="cuda", dtype=torch.bfloat16
    )
    expected = base.clone()
    if softcap:
        from sglang.kernels.ops.activation.softcap import softcap_inplace_logits

        softcap_inplace_logits(expected, softcap)
    logits = torch.empty_like(base)
    token = MarkovSampleStep.execute(
        base_logits=base,
        bias=torch.zeros_like(base),
        temperatures=torch.zeros(1, device="cuda"),
        key=0,
        offset=torch.zeros(1, device="cuda", dtype=torch.int64),
        step=0,
        step_dtype=torch.bfloat16,
        logits_out=logits,
        softcap=softcap,
        vocab_limit=6,
    )
    assert torch.equal(
        logits[:, :6].view(torch.uint8), expected[:, :6].view(torch.uint8)
    )
    assert torch.isneginf(logits[:, 6:]).all()
    assert token.item() == 5
    assert torch.isfinite(logits[:, :6]).all()


@pytest.mark.parametrize(
    "token_id,expected", [(5, 5), (6, None), (7, None), (1000, None)]
)
def test_chunked_prefill_excludes_padded_next_prompt_tokens(token_id, expected):
    from sglang.srt.managers.schedule_batch import ScheduleBatch

    batch = ScheduleBatch.init_new(
        reqs=[],
        req_to_token_pool=SimpleNamespace(device="cpu"),
        token_to_kv_pool_allocator=None,
        tree_cache=None,
        model_config=SimpleNamespace(vocab_size=8, token_id_vocab_size=6),
        spec_algorithm=None,
        chunked_req=SimpleNamespace(extend_end=1, origin_input_ids=[1, token_id]),
        device="cpu",
    )
    assert batch.chunked_req_next_prompt_token == expected


@pytest.fixture
def encoder():
    torch.manual_seed(7)
    model = Inkling2VisionEncoder(
        dict(
            temporal_patch_size=2,
            native_patch_size=2,
            adapter_merge_size=2,
            projection_hidden_dim=32,
            projector_bias=True,
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            mlp_ratio=2.0,
            posemb_grid_size=4,
            layer_norm_eps=1e-5,
        ),
        text_hidden_size=24,
    ).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("gamma"):
                param.fill_(0.1)
            elif "ln_" in name and name.endswith("weight"):
                param.fill_(1)
            else:
                param.normal_(std=0.1)
    return model


def test_multiple_images_have_independent_attention(encoder):
    patches = torch.randn(3, 2, 4, 4, 3, dtype=torch.bfloat16)
    grid = torch.tensor([[1, 1, 1], [1, 1, 2]])
    # Workaround for #53277: the 4-gpu-gb300 host g++ rejects Inductor's CPU
    # -march=armv9-a; drop once that runner has GCC >= 12.
    stance = "force_eager" if is_host_cpu_arm64() else "default"
    with torch.compiler.set_stance(stance), torch.inference_mode():
        expected = encoder(patches, grid)
        modified = patches.clone()
        modified[1:] *= -2
        actual = encoder(modified, grid)
    assert expected.shape == (3, 24)
    assert expected.dtype == torch.bfloat16
    assert torch.isfinite(expected).all()
    assert torch.equal(expected[:1], actual[:1])
    assert not torch.equal(expected[1:], actual[1:])


def _processor():
    from sglang.srt.multimodal.inkling2.processor import Inkling2MultimodalProcessor

    processor = Inkling2MultimodalProcessor.__new__(Inkling2MultimodalProcessor)
    processor.image_processor = Inkling2ImageProcessor()
    processor.IMAGE_TOKEN_ID = IMAGE_TOKEN_ID
    return processor


def _data_uri(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def test_image_expansion_matches_training_hydration():
    """Serving expands each rendered placeholder exactly as training hydrates
    the same image, so prompts and pixels agree across the two pipelines."""
    image_processor = Inkling2ImageProcessor()
    content, sources, hydrated = [], [], []
    for index, size in enumerate([(41, 39), (80, 81)]):
        uri = _data_uri(Image.new("RGBA", size, (30, 70, 110, 128)))
        content += [
            {"type": "text", "text": f"Image {index}:"},
            {"type": "image_url", "image_url": {"url": uri}},
        ]
        sources.append(ImageData(url=uri))
        hydrated.append(
            image_processor.preprocess_image_for_training(
                location=uri,
                size=size,
                num_tokens=image_processor.count_tokens_for_image(*size),
                image_token_id=IMAGE_TOKEN_ID,
            )
        )
    prompt = render_inkling_messages(
        [{"role": "user", "content": content}], spec="inkling2"
    )
    expected_tokens = []
    images = iter(hydrated)
    for token in prompt:
        expected_tokens += (
            next(images).int_tokens if token == IMAGE_TOKEN_ID else [token]
        )
    result = _processor().assemble(prompt, sources)
    assert result.input_ids == expected_tokens
    assert result.im_token_id == IMAGE_TOKEN_ID
    assert len(result.mm_items) == 2
    for item, expected in zip(result.mm_items, hydrated):
        assert torch.equal(item.feature, expected.vision_patches_bthwc)
        assert torch.equal(item.vision_grid_thw, expected.vision_grid_thw)
        assert torch.equal(item.vision_original_thw, expected.vision_original_thw)
        start, end = item.offsets[0]
        assert result.input_ids[start : end + 1] == expected.int_tokens


def test_epd_rebuild_matches_colocated_expansion():
    """A language-only server rebuilds the colocated prompt and image spans from grids."""
    from sglang.srt.multimodal.inkling2.processor import build_encoder_inputs
    from sglang.srt.multimodal.modality import Modality

    processor = _processor()
    images = [Image.new("RGB", (41, 39), "red"), Image.new("RGB", (80, 81), "blue")]
    prompt = [5, IMAGE_TOKEN_ID, 6, 7, IMAGE_TOKEN_ID, 8]
    colocated = processor.assemble(prompt, images)
    encoded = build_encoder_inputs(images, Modality.IMAGE)
    for item, reference in zip(encoded.mm_items, colocated.mm_items):
        assert torch.equal(item.feature, reference.feature)
        assert torch.equal(item.vision_grid_thw, reference.vision_grid_thw)
    rows = sum(
        end - start + 1 for item in colocated.mm_items for start, end in item.offsets
    )
    embeddings = torch.arange(rows * 2, dtype=torch.float32).reshape(rows, 2)
    rebuilt = processor.get_validated_mm_data(
        prompt,
        {Modality.IMAGE: embeddings},
        img_grid_thw=encoded["image_grid_thw"],
    )
    assert rebuilt.input_ids == colocated.input_ids
    assert [item.offsets for item in rebuilt.mm_items] == [
        item.offsets for item in colocated.mm_items
    ]
    assert torch.equal(
        torch.cat([item.precomputed_embeddings for item in rebuilt.mm_items]),
        embeddings,
    )
    with pytest.raises(ValueError, match="encoded image count"):
        processor.get_mm_data(
            prompt,
            {Modality.IMAGE: embeddings},
            img_grid_thw=encoded["image_grid_thw"][:1],
        )
    with pytest.raises(ValueError, match="images only"):
        build_encoder_inputs(images, Modality.VIDEO)


def test_mxfp8_cache_needs_the_fused_decode_prologue():
    """SM90 and SM120 decode an MXFP8 cache only through the relative-bias decode
    kernel, so attention without the fused decode prologue fails at construction
    on any worker that can decode. A PD prefill worker with no role switch and
    either no decode graph capture or a speculative target, other caches and
    FA4's MXFP8 path build as before."""
    from sglang.srt.model_executor.cuda_graph_config import Backend

    full = Backend.FULL
    decoding_workers = [
        dict(mode="null"),
        dict(mode="decode"),
        dict(mode="prefill", role_switch=True),
        dict(mode="prefill", decode_graph=full),
        dict(mode="null", spec="NGRAM", decode_graph=full),
        dict(mode="prefill", spec="NGRAM", decode_graph=full, role_switch=True),
    ]
    for sm in (90, 120):
        for worker in decoding_workers:
            with pytest.raises(ValueError, match=f"mxfp8 on SM{sm} needs"):
                build(sm, **worker)
        build(sm, mode="prefill")
        build(sm, mode="prefill", spec="NGRAM", decode_graph=full)
        build(sm, fused=True)
        build(sm, kv_cache_dtype="auto")
    build(100)


@contextmanager
def _qkvr_target(
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
    q_bias: bool = False,
    d_rel: int = 1,
):
    config = Inkling2ModelConfig(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        d_rel=d_rel,
        rel_extent=16,
        sliding_window_size=16,
        q_bias=q_bias,
        o_bias=False,
        local_layer_ids=[],
        n_layers_per_attn_res_block=1,
        n_routed_experts=2,
        num_experts_per_tok=1,
    )
    reset_context()
    try:
        publish(
            ServerArgs(model_path="dummy", device="cpu", tp_size=tp_size),
            role="test",
            ranks=SpawnRanks(world_rank=tp_rank),
        )
        with (
            override_platform(is_sm120=False, is_sm90=False),
            set_default_torch_dtype(torch.float32),
        ):
            attn = Inkling2Attention(
                config, layer_id=0, is_local=False, prefix="llm.layers.0.attn"
            )
        target = Inkling2ForConditionalGeneration.__new__(
            Inkling2ForConditionalGeneration
        )
        nn.Module.__init__(target)
        target.visual, target.quant_config = None, None
        target.eplb_by_model, target.expert_placement = False, None
        target.llm = nn.Module()
        layer = nn.Module()
        layer.attn = nn.Module()
        layer.attn.kvqr = attn.kvqr
        target.llm.layers = nn.ModuleList([layer])
        yield target, attn
    finally:
        reset_context()


def _dyadic(shape, *, seed: int, denom: float):
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(-7, 8, shape, generator=gen, dtype=torch.float32) / denom


def _raw_qkvr_tensors(*, d_rel: int = 1, seed: int = 0):
    specs = (
        ("wq_du", 16),
        ("wk_dv", 8),
        ("wv_dv", 8),
        ("wr_du", 4 * d_rel),
        ("gate_attn", 16),
        ("attn_sink_proj", 4),
    )
    weights = {
        name: _dyadic((rows, 16), seed=seed + i + 1, denom=4.0)
        for i, (name, rows) in enumerate(specs)
    }
    biases = {
        name: _dyadic((rows,), seed=seed + 100 + i + 1, denom=8.0)
        for i, (name, rows) in enumerate(specs)
    }
    return specs, weights, biases


def _reference_project_sources(
    sources, specs, weights, biases, *, tp_rank: int, tp_size: int, active_biases
):
    src_by_proj = {
        "wq_du": sources.q,
        "wk_dv": sources.k,
        "wv_dv": sources.v,
        "wr_du": sources.q,
        "gate_attn": sources.q,
        "attn_sink_proj": sources.q,
    }
    expected = []
    for name, _ in specs:
        w_rank = weights[name].chunk(tp_size, dim=0)[tp_rank]
        b_rank = (
            biases[name].chunk(tp_size, dim=0)[tp_rank]
            if name in active_biases
            else None
        )
        expected.append(F.linear(src_by_proj[name], w_rank, b_rank))
    return tuple(expected)


def _named_qkvr_entries(specs, weights, biases, *, q_bias: bool):
    entries = [
        (f"model.llm.layers.0.attn.{name}.weight", weights[name]) for name, _ in specs
    ]
    if q_bias:
        entries.append(("model.llm.layers.0.attn.wq_du.bias", biases["wq_du"]))
    return entries


def _legacy_packed_qkvr_entries(
    specs,
    weights,
    biases,
    *,
    q_bias: bool,
    pad_rows: int = 0,
    q_bias_only: bool = False,
):
    packed_w = torch.cat([weights[name] for name, _ in specs], dim=0)
    if pad_rows:
        packed_w = torch.cat(
            [packed_w, torch.full((pad_rows, packed_w.shape[1]), 99.0)], dim=0
        )
    entries = [("model.llm.layers.0.attn.qkvr.weight", packed_w)]
    if q_bias:
        if q_bias_only:
            packed_b = biases["wq_du"]
        else:
            packed_b = torch.cat([biases[name] for name, _ in specs], dim=0)
            if pad_rows:
                packed_b = torch.cat([packed_b, torch.full((pad_rows,), 99.0)], dim=0)
        entries.append(("model.llm.layers.0.attn.qkvr.bias", packed_b))
    return entries


def _assert_project_sources_matches(
    attn,
    sources,
    specs,
    weights,
    biases,
    *,
    tp_rank: int,
    tp_size: int,
    local_stride: int,
    active_biases,
):
    with override_platform(is_sm120=False), torch.inference_mode():
        actual = attn._project_sources(sources)
        expected = _reference_project_sources(
            sources,
            specs,
            weights,
            biases,
            tp_rank=tp_rank,
            tp_size=tp_size,
            active_biases=active_biases,
        )
    assert all(t.stride() == (local_stride, 1) for t in actual)
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got, want)


@pytest.mark.parametrize(
    "tp_size,d_rel,checkpoint_format,q_bias",
    [
        (1, 1, "named", False),
        (1, 1, "named", True),
        (2, 1, "named", True),
        (2, 1, "legacy_unpadded", False),
        (1, 1, "legacy_unpadded", True),
        (2, 1, "legacy_unpadded", True),
        (2, 1, "legacy_padded", True),
        (2, 4, "legacy_tp1_padded", True),
        (1, 1, "legacy_tp2_padded", True),
    ],
)
def test_qkvr_load_and_project_sources_matches_per_projection_linear(
    tp_size, d_rel, checkpoint_format, q_bias
):
    specs, weights, biases = _raw_qkvr_tensors(d_rel=d_rel, seed=11)
    sum_6 = sum(rows for _, rows in specs)
    local_sum = sum_6 // tp_size
    local_pad = -local_sum % 8
    local_stride = local_sum + local_pad
    if checkpoint_format == "named":
        entries = _named_qkvr_entries(specs, weights, biases, q_bias=q_bias)
        active_biases = {"wq_du"} if q_bias else set()
    else:
        pad_rows = (
            0
            if checkpoint_format == "legacy_unpadded"
            else -sum_6 % 8
            if checkpoint_format == "legacy_tp1_padded"
            else 2 * (-(sum_6 // 2) % 8)
            if checkpoint_format == "legacy_tp2_padded"
            else local_pad * tp_size
        )
        entries = _legacy_packed_qkvr_entries(
            specs, weights, biases, q_bias=q_bias, pad_rows=pad_rows
        )
        active_biases = {name for name, _ in specs} if q_bias else set()

    expected_loaded = {"llm.layers.0.attn.kvqr.weight"} | (
        {"llm.layers.0.attn.kvqr.bias"} if q_bias else set()
    )
    xq = _dyadic((5, 16), seed=501, denom=2.0)
    xk = _dyadic((5, 16), seed=502, denom=2.0)
    xv = _dyadic((5, 16), seed=503, denom=2.0)
    empty = torch.empty((0, 16), dtype=torch.float32)

    for tp_rank in range(tp_size):
        with _qkvr_target(
            tp_rank=tp_rank, tp_size=tp_size, q_bias=q_bias, d_rel=d_rel
        ) as (target, attn):
            assert target.load_weights(entries) == expected_loaded
            if local_pad:
                assert not attn.kvqr.weight[-local_pad:].any()
                if q_bias:
                    assert not attn.kvqr.bias[-local_pad:].any()

            for sources in (
                AttentionSources(xq, xk, xv),
                AttentionSources(xq, xq, xq),
                AttentionSources(xq, xq, xv),
                AttentionSources(empty, empty.clone(), empty.clone()),
            ):
                _assert_project_sources_matches(
                    attn,
                    sources,
                    specs,
                    weights,
                    biases,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    local_stride=local_stride,
                    active_biases=active_biases,
                )

            if q_bias and checkpoint_format == "legacy_unpadded":
                w_ptr, b_ptr = attn.kvqr.weight.data_ptr(), attn.kvqr.bias.data_ptr()
                sources = AttentionSources(xq, xk, xv)
                _, w2, b2 = _raw_qkvr_tensors(d_rel=d_rel, seed=211)
                target.load_weights(_named_qkvr_entries(specs, w2, b2, q_bias=True))
                assert attn.kvqr.weight.data_ptr() == w_ptr
                assert attn.kvqr.bias.data_ptr() == b_ptr
                _assert_project_sources_matches(
                    attn,
                    sources,
                    specs,
                    w2,
                    b2,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    local_stride=local_stride,
                    active_biases={"wq_du"},
                )
                target.load_weights(entries)
                _, w3, b3 = _raw_qkvr_tensors(d_rel=d_rel, seed=311)
                target.load_weights(
                    _legacy_packed_qkvr_entries(
                        specs, w3, b3, q_bias=True, q_bias_only=True
                    )
                )
                assert attn.kvqr.bias.data_ptr() == b_ptr
                _assert_project_sources_matches(
                    attn,
                    sources,
                    specs,
                    w3,
                    b3,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    local_stride=local_stride,
                    active_biases={"wq_du"},
                )


def test_qkvr_load_weights_rejects_invalid_and_mixed_checkpoints():
    """Malformed qkvr checkpoints fail loudly instead of silently padding."""
    specs, weights, biases = _raw_qkvr_tensors(d_rel=1, seed=31)
    named = _named_qkvr_entries(specs, weights, biases, q_bias=False)
    packed = _legacy_packed_qkvr_entries(specs, weights, biases, q_bias=False)
    sum_6 = packed[0][1].shape[0]
    q_full = weights["wq_du"].shape[0]
    qkvr_w = "model.llm.layers.0.attn.qkvr.weight"
    kvqr_w = "model.llm.layers.0.attn.kvqr.weight"
    wq_w = "model.llm.layers.0.attn.wq_du.weight"

    for bad_entries, match in (
        ([named[0], packed[0]], "mixes packed and unpacked"),
        ([packed[0], named[0]], "mixes packed and unpacked"),
        ([packed[0], packed[0]], "Repeated checkpoint tensor"),
        ([named[0], named[0]], "Repeated checkpoint tensor"),
        (named[:-1], "Missing checkpoint tensors"),
        ([(qkvr_w, torch.tensor(0.0))], "expected ndim"),
        ([(qkvr_w, torch.zeros(sum_6, 15))], "expected ndim"),
        ([(qkvr_w, torch.zeros(sum_6 - 1, 16))], "unexpected packed qkvr rows"),
        ([(kvqr_w, torch.zeros(sum_6, 16))], "Unsupported packed runtime tensor"),
        ([(wq_w, torch.zeros(q_full - 1, 16))], "expected shape"),
        ([(wq_w, torch.zeros(q_full, 15))], "expected shape"),
    ):
        with _qkvr_target(tp_rank=0, tp_size=2, q_bias=False) as (target, _):
            with pytest.raises(ValueError, match=match):
                target.load_weights(bad_entries)

    with _qkvr_target(tp_rank=0, tp_size=2, q_bias=True) as (target, _):
        with pytest.raises(ValueError, match="Missing checkpoint tensors"):
            target.load_weights(
                [*named, ("model.llm.layers.0.attn.wk_dv.bias", biases["wk_dv"])]
            )

    with _qkvr_target(tp_rank=0, tp_size=2, q_bias=True) as (target, _):
        with pytest.raises(ValueError, match="expected shape"):
            target.load_weights(
                [
                    *named,
                    ("model.llm.layers.0.attn.wq_du.bias", torch.zeros(q_full - 1)),
                ]
            )

    with _qkvr_target(tp_rank=0, tp_size=1, q_bias=False, d_rel=4) as (target, _):
        with pytest.raises(ValueError, match="unexpected packed qkvr rows"):
            target.load_weights([(qkvr_w, torch.zeros(96, 16))])

    with _qkvr_target(tp_rank=0, tp_size=1, q_bias=False) as (target, attn):
        target.load_weights(named)
        before = attn.kvqr.weight.detach().clone()
        modified_k = weights["wk_dv"] + 1.0
        bad_batch = [
            ("model.llm.layers.0.attn.wk_dv.weight", modified_k),
            (kvqr_w, torch.zeros_like(before)),
        ]
        bad_bias_batch = [
            ("model.llm.layers.0.attn.wk_dv.weight", modified_k),
            ("model.llm.layers.0.attn.kvqr.bias", torch.zeros(1)),
        ]
        for container in (
            bad_batch,
            dict(bad_batch).items(),
            bad_bias_batch,
            dict(bad_bias_batch).items(),
        ):
            with pytest.raises(ValueError, match="Unsupported packed runtime tensor"):
                target.load_weights(container)
            assert torch.equal(attn.kvqr.weight.detach(), before)
        target.load_weights([("mtp.layers.0.attn.kvqr.weight", torch.zeros(1)), *named])
        target.load_weights(iter(named))


def _assert_cuda_3slice_prefill(target, attn, specs, biases, monkeypatch):
    int_weights = {
        name: torch.randint(
            -2,
            3,
            (rows, 16),
            generator=torch.Generator().manual_seed(700 + i),
            dtype=torch.float32,
        )
        for i, (name, rows) in enumerate(specs)
    }
    target.load_weights(_named_qkvr_entries(specs, int_weights, biases, q_bias=False))
    attn.to(device="cuda", dtype=torch.bfloat16)
    w_cuda = attn.kvqr.weight
    m_min = SLICED_QKVR_MIN_TOKENS
    xq_c = torch.randint(
        -1, 2, (m_min, 16), generator=torch.Generator().manual_seed(710)
    ).to(device="cuda", dtype=torch.bfloat16)
    xk_c = torch.randint(
        -1, 2, (m_min, 16), generator=torch.Generator().manual_seed(711)
    ).to(device="cuda", dtype=torch.bfloat16)
    xv_c = torch.randint(
        -1, 2, (m_min, 16), generator=torch.Generator().manual_seed(712)
    ).to(device="cuda", dtype=torch.bfloat16)
    src_min = AttentionSources(xq_c, xk_c, xv_c)
    src_below = AttentionSources(
        xq_c[: m_min - 1], xk_c[: m_min - 1], xv_c[: m_min - 1]
    )

    def _fail_forward(*args, **kwargs):
        raise AssertionError("must use sliced prefill")

    with torch.inference_mode():
        assert attn._can_use_qkvr_fast_path()
        handle = nn.modules.module.register_module_forward_hook(lambda m, i, o: o)
        try:
            assert not attn._can_use_qkvr_fast_path()
        finally:
            handle.remove()
        assert attn._can_slice_qkvr_prefill(
            sources=src_min, weight=w_cuda, bias=None, v_lo=4, q_lo=8
        )
        assert not attn._can_slice_qkvr_prefill(
            sources=src_below, weight=w_cuda, bias=None, v_lo=4, q_lo=8
        )
        assert not attn._can_slice_qkvr_prefill(
            sources=src_min,
            weight=w_cuda,
            bias=torch.zeros(w_cuda.shape[0], device="cuda", dtype=torch.bfloat16),
            v_lo=4,
            q_lo=8,
        )
        assert not attn._can_slice_qkvr_prefill(
            sources=AttentionSources(xq_c.t().contiguous().t(), xk_c, xv_c),
            weight=w_cuda,
            bias=None,
            v_lo=4,
            q_lo=8,
        )
        assert not attn._can_slice_qkvr_prefill(
            sources=AttentionSources(xq_c[:1].expand(m_min, 16), xk_c, xv_c),
            weight=w_cuda,
            bias=None,
            v_lo=4,
            q_lo=8,
        )
        with torch.autocast("cuda", dtype=torch.float16):
            assert not attn._can_slice_qkvr_prefill(
                sources=src_min, weight=w_cuda, bias=None, v_lo=4, q_lo=8
            )
        with override_platform(is_sm120=True), monkeypatch.context() as mp:
            mp.setattr(attn.kvqr, "forward", _fail_forward)
            actual = attn._project_sources(src_min)
        w_cuda_ref = {
            name: w.to(device="cuda", dtype=torch.bfloat16)
            for name, w in int_weights.items()
        }
        expected = _reference_project_sources(
            src_min,
            specs,
            w_cuda_ref,
            biases,
            tp_rank=1,
            tp_size=2,
            active_biases=set(),
        )
        assert all(t.stride() == (w_cuda.shape[0], 1) for t in actual)
        for got, want in zip(actual, expected, strict=True):
            assert torch.equal(got, want)
    with torch.enable_grad():
        assert not attn._can_slice_qkvr_prefill(
            sources=AttentionSources(xq_c.clone().requires_grad_(True), xk_c, xv_c),
            weight=w_cuda,
            bias=None,
            v_lo=4,
            q_lo=8,
        )


def test_qkvr_3slice_prefill_parity_and_guards(monkeypatch):
    specs, weights, biases = _raw_qkvr_tensors(d_rel=1, seed=41)
    entries = _named_qkvr_entries(specs, weights, biases, q_bias=False)
    with _qkvr_target(tp_rank=1, tp_size=2, q_bias=False) as (target, attn):
        target.load_weights(entries)
        sources = AttentionSources(
            _dyadic((5, 20), seed=601, denom=2.0)[:, :16],
            _dyadic((5, 20), seed=611, denom=2.0)[:, :16],
            _dyadic((5, 20), seed=621, denom=2.0)[:, :16],
        )
        with torch.inference_mode():
            projected = attn._project_qkvr_3src_sliced(
                sources=sources, weight=attn.kvqr.weight, v_lo=4, q_lo=8
            )
            actual = attn._split_qkvr(projected)
            expected = _reference_project_sources(
                sources,
                specs,
                weights,
                biases,
                tp_rank=1,
                tp_size=2,
                active_biases=set(),
            )
        assert all(t.stride() == (projected.shape[1], 1) for t in actual)
        for got, want in zip(actual, expected, strict=True):
            assert torch.equal(got, want)

        cpu_src = AttentionSources(
            torch.zeros((SLICED_QKVR_MIN_TOKENS, 16), dtype=torch.bfloat16),
            torch.zeros((SLICED_QKVR_MIN_TOKENS, 16), dtype=torch.bfloat16),
            torch.zeros((SLICED_QKVR_MIN_TOKENS, 16), dtype=torch.bfloat16),
        )
        assert not attn._can_slice_qkvr_prefill(
            sources=cpu_src,
            weight=attn.kvqr.weight.to(torch.bfloat16),
            bias=None,
            v_lo=4,
            q_lo=8,
        )

        if torch.cuda.is_available():
            _assert_cuda_3slice_prefill(target, attn, specs, biases, monkeypatch)


def test_kvqr_raw_loaders_fail_fast_on_mixed_keys_and_nccl_uses_canonical_wire(
    tmp_path, monkeypatch
):
    """Renaming qkvr -> kvqr rejects mixed-version keyed stores in both directions,
    while positional NCCL remote_instance transfers stay canonical across old/new peers."""
    from contextlib import nullcontext

    from safetensors.torch import save_file

    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.connector import ConnectorType
    from sglang.srt.model_executor.model_runner_components.weight_exporter import (
        WeightExporter,
    )
    from sglang.srt.model_loader import loader as loader_mod
    from sglang.srt.model_loader.loader import (
        PreshardedModelLoader,
        RemoteInstanceModelLoader,
        RemoteModelLoader,
        ShardedStateLoader,
    )

    monkeypatch.setattr(loader_mod, "_get_quantization_config", lambda *_: None)
    monkeypatch.setattr(loader_mod, "post_load_weights", lambda *_: None)
    monkeypatch.setattr(loader_mod.current_platform, "synchronize", lambda: None)
    monkeypatch.setattr(loader_mod.current_platform, "empty_cache", lambda: None)

    specs, weights, biases = _raw_qkvr_tensors(d_rel=1, seed=53)
    entries = _named_qkvr_entries(specs, weights, biases, q_bias=True)
    xq = _dyadic((4, 16), seed=801, denom=2.0)
    xk = _dyadic((4, 16), seed=802, denom=2.0)
    xv = _dyadic((4, 16), seed=803, denom=2.0)
    sources = AttentionSources(xq, xk, xv)

    def _legacy_key_model(canonical_state):
        # Exact mirror of the kvqr-only target with legacy `.attn.qkvr.` parameter names.
        m = nn.Module()
        m.llm = nn.Module()
        layer = nn.Module()
        layer.attn = nn.Module()
        layer.attn.qkvr = nn.Module()
        layer.attn.qkvr.weight = nn.Parameter(
            torch.zeros_like(canonical_state["llm.layers.0.attn.qkvr.weight"]),
            requires_grad=False,
        )
        layer.attn.qkvr.bias = nn.Parameter(
            torch.zeros_like(canonical_state["llm.layers.0.attn.qkvr.bias"]),
            requires_grad=False,
        )
        m.llm.layers = nn.ModuleList([layer])
        return m

    class _MemKVClient:
        def __init__(self):
            self.store = {}

        def set(self, key, tensor):
            self.store[key] = tensor.detach().clone()

        def weight_iterator(self, rank):
            prefix = f"m/keys/rank_{rank}/"
            for k, v in list(self.store.items()):
                if k.startswith(prefix):
                    yield k[len(prefix) :], v.clone()

    for tp_size in (1, 2):
        for tp_rank in range(tp_size):
            monkeypatch.setattr(
                loader_mod, "_checkpoint_shard_rank", lambda r=tp_rank: r
            )
            sharded_dir = tmp_path / f"sharded_tp{tp_size}_r{tp_rank}"
            sharded_dir.mkdir()
            legacy_dir = tmp_path / f"legacy_tp{tp_size}_r{tp_rank}"
            legacy_dir.mkdir()
            kv_client = _MemKVClient()
            monkeypatch.setattr(
                loader_mod,
                "create_remote_connector",
                lambda *_, c=kv_client: nullcontext(c),
            )
            monkeypatch.setattr(
                loader_mod, "get_connector_type", lambda *_: ConnectorType.KV
            )

            # Build seed model, save sharded + Redis dumps, and capture canonical NCCL wire.
            with _qkvr_target(tp_rank=tp_rank, tp_size=tp_size, q_bias=True) as (
                seed_model,
                seed_attn,
            ):
                seed_model.load_weights(entries)
                expected_w = seed_attn.kvqr.weight.detach().clone()
                expected_b = seed_attn.kvqr.bias.detach().clone()
                local_stride = sum(seed_attn.split_sizes)
                canonical_state = {
                    "llm.layers.0.attn.qkvr.weight": seed_attn.kvqr_to_canonical(
                        expected_w
                    ),
                    "llm.layers.0.attn.qkvr.bias": seed_attn.kvqr_to_canonical(
                        expected_b
                    ),
                }
                # Presharded structural signature automatically distinguishes kvqr vs qkvr.
                new_sig = PreshardedModelLoader._hash_structural_signature(
                    sorted(
                        (k, tuple(v.shape), str(v.dtype))
                        for k, v in seed_model.state_dict().items()
                    )
                )
                old_sig = PreshardedModelLoader._hash_structural_signature(
                    sorted(
                        (k, tuple(v.shape), str(v.dtype))
                        for k, v in canonical_state.items()
                    )
                )
                assert new_sig != old_sig

                ShardedStateLoader.save_model(seed_model, str(sharded_dir))
                RemoteModelLoader.save_model(
                    seed_model, str(sharded_dir), "redis://host:6379/m"
                )
                save_file(
                    canonical_state,
                    str(
                        legacy_dir
                        / ShardedStateLoader.DEFAULT_PATTERN.format(
                            rank=tp_rank, part=0
                        )
                    ),
                )

                # Mount full Inkling2Attention for NCCL hook + transfer_engine tests.
                seed_model.llm.layers[0].attn = seed_attn
                te_loader = RemoteInstanceModelLoader(
                    LoadConfig(
                        load_format="remote_instance",
                        remote_instance_weight_loader_backend="transfer_engine",
                    )
                )
                rdma_called = False

                class _FakeTE:
                    def batch_transfer_sync_read(self, *args):
                        nonlocal rdma_called
                        rdma_called = True
                        return 0

                # New transfer_engine client rejects pre-upgrade seed (qkvr keys).
                legacy_te_info = {
                    k.replace(".attn.kvqr.", ".attn.qkvr."): (
                        1000 + i,
                        v.numel(),
                        v.element_size(),
                    )
                    for i, (k, v) in enumerate(seed_model.named_parameters())
                }
                monkeypatch.setattr(
                    loader_mod,
                    "get_remote_instance_transfer_engine_info_per_rank",
                    lambda *_, info=legacy_te_info: ("sess", info),
                )
                assert not te_loader.load_model_from_remote_instance_by_transfer_engine(
                    seed_model, _FakeTE(), "http://seed:30000", tp_rank
                )
                assert not rdma_called

                # Old transfer_engine client rejects new seed (kvqr keys).
                new_te_info = {
                    k: (2000 + i, v.numel(), v.element_size())
                    for i, (k, v) in enumerate(seed_model.named_parameters())
                }
                monkeypatch.setattr(
                    loader_mod,
                    "get_remote_instance_transfer_engine_info_per_rank",
                    lambda *_, info=new_te_info: ("sess", info),
                )
                assert not te_loader.load_model_from_remote_instance_by_transfer_engine(
                    _legacy_key_model(canonical_state),
                    _FakeTE(),
                    "http://seed:30000",
                    tp_rank,
                )
                assert not rdma_called

                # New NCCL seed broadcasts canonical [Q, K, V, ...] without mutating live weights.
                wire_from_new = []
                exporter = WeightExporter(
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    gpu_id=0,
                    get_model_path=lambda: "",
                    get_model=lambda m=seed_model: m,
                )
                exporter._weights_send_group[f"g_29500_{tp_rank}"] = object()
                monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
                monkeypatch.setattr(
                    torch.distributed,
                    "broadcast",
                    lambda t, src, group: wire_from_new.append(t.detach().clone()),
                )
                monkeypatch.setattr(
                    torch.distributed.distributed_c10d,
                    "destroy_process_group",
                    lambda *_: None,
                )
                ok, msg = exporter.send_weights_to_remote_instance(
                    master_address="127.0.0.1",
                    ports=",".join(["29500"] * tp_size),
                    group_name="g",
                )
                assert ok, msg
                assert torch.equal(seed_attn.kvqr.weight, expected_w)
                assert torch.equal(seed_attn.kvqr.bias, expected_b)
                param_names = [n for n, _ in seed_model.named_parameters()]
                w_idx = param_names.index("llm.layers.0.attn.kvqr.weight")
                b_idx = param_names.index("llm.layers.0.attn.kvqr.bias")
                assert torch.equal(
                    wire_from_new[w_idx],
                    canonical_state["llm.layers.0.attn.qkvr.weight"],
                )
                assert torch.equal(
                    wire_from_new[b_idx],
                    canonical_state["llm.layers.0.attn.qkvr.bias"],
                )

            # Rollback checks (old-key reader vs new kvqr dumps): fail fast with KeyError.
            sharded_loader = ShardedStateLoader(LoadConfig(load_format="sharded_state"))
            remote_loader = RemoteModelLoader(LoadConfig(load_format="remote"))
            model_cfg = SimpleNamespace(
                model_path=str(sharded_dir), revision=None, dtype=torch.float32
            )
            legacy_cfg = SimpleNamespace(
                model_path=str(legacy_dir), revision=None, dtype=torch.float32
            )
            model_cfg.is_lm_only = legacy_cfg.is_lm_only = False
            device_cfg = SimpleNamespace(device="cpu")

            old_reader = _legacy_key_model(canonical_state)
            monkeypatch.setattr(
                loader_mod, "_initialize_model", lambda *_, m=old_reader: m
            )
            with pytest.raises(KeyError, match=r"llm\.layers\.0\.attn\.kvqr\."):
                sharded_loader.load_model(
                    model_config=model_cfg, device_config=device_cfg
                )
            with pytest.raises(KeyError, match=r"llm\.layers\.0\.attn\.kvqr\."):
                remote_loader._load_model_from_remote_kv(
                    _legacy_key_model(canonical_state), model_cfg, kv_client
                )

            # Upgrade checks (new kvqr reader vs old qkvr dumps + new dumps + canonical NCCL wire).
            old_kv = _MemKVClient()
            for k, v in canonical_state.items():
                old_kv.set(f"m/keys/rank_{tp_rank}/{k}", v)

            with _qkvr_target(tp_rank=tp_rank, tp_size=tp_size, q_bias=True) as (
                dst_model,
                dst_attn,
            ):
                monkeypatch.setattr(
                    loader_mod, "_initialize_model", lambda *_, m=dst_model: m
                )
                with pytest.raises(KeyError, match=r"llm\.layers\.0\.attn\.qkvr\."):
                    sharded_loader.load_model(
                        model_config=legacy_cfg, device_config=device_cfg
                    )
                with pytest.raises(KeyError, match=r"llm\.layers\.0\.attn\.qkvr\."):
                    remote_loader._load_model_from_remote_kv(
                        dst_model, model_cfg, old_kv
                    )

                # New-to-new sharded and Redis KV round-trips succeed bit-for-bit.
                dst_attn.kvqr.weight.data.zero_()
                dst_attn.kvqr.bias.data.zero_()
                sharded_loader.load_model(
                    model_config=model_cfg, device_config=device_cfg
                )
                assert torch.equal(dst_attn.kvqr.weight, expected_w)
                assert torch.equal(dst_attn.kvqr.bias, expected_b)

                dst_attn.kvqr.weight.data.zero_()
                dst_attn.kvqr.bias.data.zero_()
                remote_loader._load_model_from_remote_kv(
                    dst_model, model_cfg, kv_client
                )
                assert torch.equal(dst_attn.kvqr.weight, expected_w)
                assert torch.equal(dst_attn.kvqr.bias, expected_b)

                # Canonical NCCL wire (from old or new seed) -> new kvqr client matches 6-way F.linear.
                dst_model.llm.layers[0].attn = dst_attn
                dst_attn.kvqr.weight.data.zero_()
                dst_attn.kvqr.bias.data.zero_()
                nccl_loader = RemoteInstanceModelLoader(
                    LoadConfig(
                        load_format="remote_instance",
                        remote_instance_weight_loader_backend="nccl",
                        tp_rank=1,  # avoid spawning HTTP thread on rank 0
                    )
                )
                fake_client = SimpleNamespace(
                    build_group=lambda **_: None,
                    _model_update_group=object(),
                )
                wire_iter = iter(wire_from_new)
                monkeypatch.setattr(
                    torch.distributed,
                    "broadcast",
                    lambda t, src, group: t.copy_(next(wire_iter)),
                )
                nccl_loader.load_model_from_remote_instance_by_nccl(
                    dst_model,
                    fake_client,
                    SimpleNamespace(dtype=torch.float32),
                    SimpleNamespace(gpu_id=0),
                )
                assert torch.equal(dst_attn.kvqr.weight, expected_w)
                assert torch.equal(dst_attn.kvqr.bias, expected_b)
                _assert_project_sources_matches(
                    dst_attn,
                    sources,
                    specs,
                    weights,
                    biases,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    local_stride=local_stride,
                    active_biases={"wq_du"},
                )


# ===== Static expert placement =====
PLACE_EXPERTS, PLACE_EP, PLACE_HIDDEN, PLACE_TOPK = 16, 4, 8, 2


@pytest.fixture
def placement_cache():
    placement._load_placement.cache_clear()
    yield
    placement._load_placement.cache_clear()


# The model's experts in slot order: every rank's loaded rows, concatenated.
def _placement_experts(full, slots):
    rows = []
    for rank in range(PLACE_EP):
        shard = SimpleNamespace(
            expert_slots=slots,
            num_global_experts=PLACE_EXPERTS,
            ep_size=PLACE_EP,
            ep_rank=rank,
        )
        rows.append(moe.Inkling2Experts._local_expert_rows(shard, full))
    return torch.cat(rows)


# Reference routed MoE: top-k over biased gate scores, weighted sum of expert outputs.
def _placement_moe(gate_weight, gate_bias, experts, x):
    scores = x @ gate_weight.T + gate_bias
    weights, ids = scores.softmax(-1).topk(PLACE_TOPK, dim=-1)
    return torch.einsum(
        "tk,tkd->td", weights, torch.einsum("tkdh,th->tkd", experts[ids], x)
    )


def test_placement_preserves_routed_output():
    """Slot s must hold logical expert slots[s] in the gate weight, the gate bias,
    and the expert shards; the inverse permutation anywhere routes to the wrong expert.
    Loads through the loaders the gate attaches, so an unattached loader also fails."""
    torch.manual_seed(0)
    gate_weight = torch.randn(PLACE_EXPERTS, PLACE_HIDDEN)
    gate_bias = torch.randn(PLACE_EXPERTS)
    experts = torch.randn(PLACE_EXPERTS, PLACE_HIDDEN, PLACE_HIDDEN)
    x = torch.randn(32, PLACE_HIDDEN)
    slots = torch.randperm(PLACE_EXPERTS)

    config = SimpleNamespace(
        num_experts_per_tok=PLACE_TOPK,
        route_scale=1.0,
        n_routed_experts=PLACE_EXPERTS,
        hidden_size=PLACE_HIDDEN,
        use_gate_bias=True,
    )
    gate = moe.Inkling2Gate(config, expert_slots=slots)
    gate.weight.weight_loader(gate.weight, gate_weight)
    gate.bias.weight_loader(gate.bias, gate_bias)

    placed = _placement_moe(
        gate.weight.data, gate.bias.data, _placement_experts(experts, slots), x
    )
    torch.testing.assert_close(
        placed, _placement_moe(gate_weight, gate_bias, experts, x)
    )


def test_contiguous_when_unset(placement_cache):
    with envs.SGLANG_OPT_INKLING2_EXPERT_PLACEMENT_FILE.override(None):
        assert (
            placement.expert_slots_for_layer(
                layer_id=0, num_experts=PLACE_EXPERTS, ep_size=PLACE_EP
            )
            is None
        )


def test_rejects_non_permutation(tmp_path, placement_cache):
    """A slot list that repeats or drops an expert would load silently and misroute."""
    path = tmp_path / "placement.json"
    order = list(range(PLACE_EXPERTS))
    order[-1] = 0
    path.write_text(json.dumps({"slots": {"0": order}}))
    with envs.SGLANG_OPT_INKLING2_EXPERT_PLACEMENT_FILE.override(str(path)):
        with pytest.raises(ValueError, match="not a permutation"):
            placement.expert_slots_for_layer(
                layer_id=0, num_experts=PLACE_EXPERTS, ep_size=PLACE_EP
            )


def _peer_digest_group(monkeypatch, peer_digest):
    """Make the placement load see an EP group whose other rank contributes peer_digest."""
    joined = []

    def fake_all_reduce(tensor, op, group):
        assert op == torch.distributed.ReduceOp.MAX
        joined.append(tensor.clone())
        peer = torch.tensor(
            [peer_digest, -peer_digest], dtype=torch.int64, device="cpu"
        )
        tensor.copy_(torch.maximum(tensor, peer))

    monkeypatch.setattr(placement, "_ep_cpu_group", lambda: object())
    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    return joined


def _write_identity_placement(tmp_path):
    path = tmp_path / "placement.json"
    path.write_text(json.dumps({"slots": {"0": list(range(PLACE_EXPERTS))}}))
    return path


def _file_digest(path):
    return int.from_bytes(hashlib.sha256(path.read_bytes()).digest()[:8], "big") >> 1


def test_placement_ranks_must_read_the_same_file(
    tmp_path, placement_cache, monkeypatch
):
    """Ranks that read different contents at one path would route tokens to slots holding
    other experts without any error, so every rank compares digests and raises."""
    path = _write_identity_placement(tmp_path)
    load = lambda: placement.expert_slots_for_layer(
        layer_id=0, num_experts=PLACE_EXPERTS, ep_size=PLACE_EP
    )
    with envs.SGLANG_OPT_INKLING2_EXPERT_PLACEMENT_FILE.override(str(path)):
        joined = _peer_digest_group(monkeypatch, _file_digest(path))
        assert load().tolist() == list(range(PLACE_EXPERTS))
        assert len(joined) == 1

        placement._load_placement.cache_clear()
        _peer_digest_group(monkeypatch, _file_digest(path) + 1)
        with pytest.raises(RuntimeError, match="different contents"):
            load()


def test_placement_unreadable_file_fails_every_rank(
    tmp_path, placement_cache, monkeypatch
):
    """A rank that cannot read the file still joins the collective, so its peers raise
    instead of waiting for it, and it raises its own read error."""
    path = tmp_path / "missing.json"
    with envs.SGLANG_OPT_INKLING2_EXPERT_PLACEMENT_FILE.override(str(path)):
        joined = _peer_digest_group(monkeypatch, 12345)
        with pytest.raises(FileNotFoundError):
            placement.expert_slots_for_layer(
                layer_id=0, num_experts=PLACE_EXPERTS, ep_size=PLACE_EP
            )
        assert joined[0].tolist() == [-1, 1]


def test_placement_loads_under_meta_device(tmp_path, placement_cache, monkeypatch):
    """The presharded loader builds the model under torch.device("meta") for its cache key,
    where the slots and the digest check still need real tensors."""
    path = _write_identity_placement(tmp_path)
    joined = _peer_digest_group(monkeypatch, _file_digest(path))
    with envs.SGLANG_OPT_INKLING2_EXPERT_PLACEMENT_FILE.override(str(path)):
        with torch.device("meta"):
            slots = placement.expert_slots_for_layer(
                layer_id=0, num_experts=PLACE_EXPERTS, ep_size=PLACE_EP
            )
    assert slots.tolist() == list(range(PLACE_EXPERTS))
    assert len(joined) == 1


def _placement_rank(rank: int, init_file: str, path: str):
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=Path(init_file).as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    load = lambda: placement.expert_slots_for_layer(
        layer_id=0, num_experts=PLACE_EXPERTS, ep_size=2
    )
    env = envs.SGLANG_OPT_INKLING2_EXPERT_PLACEMENT_FILE
    try:
        with patch.object(
            placement, "_ep_cpu_group", return_value=torch.distributed.group.WORLD
        ):
            with env.override(None):
                assert load() is None
            placement._load_placement.cache_clear()
            # Only rank 0 has the variable, as when a single node exports it.
            with env.override(path if rank == 0 else None):
                with pytest.raises(RuntimeError, match="different contents"):
                    load()
    finally:
        torch.distributed.destroy_process_group()


def test_placement_variable_on_some_ranks_fails_every_rank(tmp_path):
    """A rank without the variable still joins the digest check,
    so the ranks that have it raise instead of waiting; unset everywhere stays off."""
    path = _write_identity_placement(tmp_path)
    torch.multiprocessing.spawn(
        _placement_rank,
        args=(str(tmp_path / "gloo-init"), str(path)),
        nprocs=2,
        join=True,
    )


def test_moe_gives_gate_and_experts_the_same_placement(
    tmp_path, placement_cache, monkeypatch
):
    """Gate rows and expert shards are permuted by separate loaders:
    a layer that places only one of them routes tokens to other experts' weights."""
    order = [2, 0, 3, 1]
    path = tmp_path / "placement.json"
    path.write_text(json.dumps({"slots": {"0": order}}))
    parallel = SimpleNamespace(
        moe_dp_size=1, moe_tp_rank=0, moe_tp_size=1, moe_ep_rank=0, moe_ep_size=2
    )
    monkeypatch.setattr(moe, "get_parallel", lambda: parallel)
    config = SimpleNamespace(
        n_routed_experts=4,
        num_experts_per_tok=2,
        hidden_size=64,
        intermediate_size=128,
        mlp_gate_softcap=0,
        mlp_up_softcap=0,
        route_scale=8.0,
        use_gate_bias=True,
    )
    with envs.SGLANG_OPT_INKLING2_EXPERT_PLACEMENT_FILE.override(str(path)):
        layer = moe.Inkling2MoE(
            config=config, layer_id=0, prefix="llm.layers.0.mlp", quant_config=None
        )
    assert layer.gate.expert_slots.tolist() == order
    assert layer.experts.expert_slots.tolist() == order


def test_presharded_cache_key_follows_the_placement_file(tmp_path, monkeypatch):
    """Presharded dumps hold expert rows in slot order: another placement must not reuse them,
    and a launch without one keeps its key."""
    loader = PreshardedModelLoader(LoadConfig(load_format="presharded"))
    monkeypatch.setattr(loader, "_compute_structural_signature", lambda _: "sig")
    model_config = SimpleNamespace(quantization=None, dtype=torch.bfloat16)
    path = tmp_path / "placement.json"

    def key():
        config = loader._collect_shard_config(model_config)
        return loader._build_subfolder_name(config), config

    with get_context().override_server_args(model_path="dummy", tp_size=4, ep_size=4):
        with envs.SGLANG_OPT_INKLING2_EXPERT_PLACEMENT_FILE.override(None):
            unset_key, unset_config = key()
        with envs.SGLANG_OPT_INKLING2_EXPERT_PLACEMENT_FILE.override(str(path)):
            path.write_text(json.dumps({"slots": {"0": [0, 1, 2, 3]}}))
            first_key, _ = key()
            path.write_text(json.dumps({"slots": {"0": [2, 0, 3, 1]}}))
            second_key, _ = key()
    assert "inkling2_expert_placement" not in unset_config
    assert len({unset_key, first_key, second_key}) == 3


def test_balance_keeps_shard_size_and_lowers_max_load():
    """Kernels assume E/ep experts per rank; balancing must hold that while it
    lowers the most loaded rank of an index-correlated popularity."""
    counts = [1000 // (e + 1) for e in range(PLACE_EXPERTS)]
    slots = placement.balance_slots(counts, PLACE_EP)
    per_rank = PLACE_EXPERTS // PLACE_EP
    assert sorted(slots) == list(range(PLACE_EXPERTS))

    def max_load(order):
        return max(
            sum(counts[e] for e in order[r * per_rank : (r + 1) * per_rank])
            for r in range(PLACE_EP)
        )

    assert max_load(slots) < max_load(list(range(PLACE_EXPERTS)))


def _placement_stub(monkeypatch, num_experts=4):
    """An expert-placement controller without devices or process groups: its moves and plans recorded."""
    import threading

    from sglang.srt.models.inkling_common import inkling2_eplb as eplb

    # No staging, pinned buffer, side stream or communicator on CPU; the log line reads the staging size.
    monkeypatch.setattr(
        eplb.InklingExpertPlacement,
        "_open_transfers",
        lambda self: setattr(self, "staging", torch.empty(0, dtype=torch.uint8)),
    )
    num_local = 2
    gate = SimpleNamespace(weight=torch.empty(num_experts, 1))
    experts = SimpleNamespace(
        w13_weight=torch.empty(num_local, 1),
        num_global_experts=num_experts,
        expert_slots=None,
    )
    p = eplb.InklingExpertPlacement(
        moes=[SimpleNamespace(gate=gate, experts=experts)],
        group=SimpleNamespace(rank_in_group=0, world_size=2, device_group=None),
    )
    gate.eplb_counts.fill_(1)  # rows counted during graph capture and warm-up
    p.events = []

    def finish():
        p.events.append("finish")
        p.inflight = None

    def launch(moe, src):
        p.events.append(("launch", src))
        p.inflight = (moe, src)

    def start():
        p.events.append("plan")
        thread = threading.Thread(target=lambda: None)
        thread.start()
        p.planning = (thread, {}, p.passes + eplb.APPLY_DELAY)

    def collect():
        p.events.append("collect")
        p.planning = None
        p.pending = [(p.moes[0], [1, 0, 2, 3]), (p.moes[0], [0, 1, 3, 2])]

    p._finish_layer, p._launch_layer, p._start_plan, p._collect_plan = (
        finish,
        launch,
        start,
        collect,
    )
    return p


def test_eplb_forward_end_schedule(monkeypatch):
    """The placement's per-forward schedule: the first forward drops counts of graph capture and warm-up; only
    prefill-carrying steps (EXTEND, MIXED) of at least COUNT_MIN_TOKENS count toward REFIT_TOKENS; the plan is collected APPLY_DELAY forwards
    after its trigger; then one layer moves per forward, each finished on the next."""
    from sglang.srt.models.inkling_common import inkling2_eplb as eplb

    monkeypatch.setattr(eplb, "COUNT_MIN_TOKENS", 8)
    monkeypatch.setattr(eplb, "REFIT_TOKENS", 16)
    monkeypatch.setattr(eplb, "APPLY_DELAY", 3)
    p = _placement_stub(monkeypatch)

    def step(tokens, mode=ForwardMode.EXTEND):
        p.on_forward_end(
            SimpleNamespace(
                forward_mode=mode,
                input_ids=torch.empty(tokens),
                global_num_token_non_padded_cpu=tokens,
            )
        )

    step(8)
    assert int(p.moes[0].gate.eplb_counts.sum()) == 0 and p.events == []
    step(7)  # under COUNT_MIN_TOKENS
    step(64, ForwardMode.DECODE)
    step(8, ForwardMode.MIXED)  # a mixed chunk carries prefill rows the gate counted
    assert p.events == [] and p.tokens == 8
    step(8)
    assert p.events == ["plan"] and p.tokens == 0
    step(8)
    step(8)
    assert p.events == ["plan"]  # nothing counted or planned while a plan is open
    step(1, ForwardMode.DECODE)
    assert p.events == ["plan", "collect", ("launch", [1, 0, 2, 3])]
    step(1, ForwardMode.DECODE)
    assert p.events[3:] == ["finish", ("launch", [0, 1, 3, 2])]
    step(1, ForwardMode.DECODE)
    assert p.events[5:] == ["finish"] and p.inflight is None and not p.pending


@pytest.mark.parametrize("from_cap", [-1, 0])
def test_eplb_stops_refitting_after_max_refits(monkeypatch, from_cap):
    """REFIT_TOKENS counted tokens start a plan until MAX_REFITS refits are done; after that they start none, so no
    expert moves again."""
    from sglang.srt.models.inkling_common import inkling2_eplb as eplb

    monkeypatch.setattr(eplb, "COUNT_MIN_TOKENS", 8)
    monkeypatch.setattr(eplb, "REFIT_TOKENS", 16)
    p = _placement_stub(monkeypatch)
    p.started, p.refits = True, eplb.MAX_REFITS + from_cap
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        input_ids=torch.empty(8),
        global_num_token_non_padded_cpu=8,
    )
    for _ in range(2):
        p.on_forward_end(batch)
    assert p.events == (["plan"] if from_cap < 0 else [])
    assert p.tokens == 0


def test_eplb_quiesce_before_a_reload(monkeypatch):
    """Before a reload rewrites the experts in place, the layer in flight is finished and the open plan and moves
    not started are dropped, so nothing moves stale bytes over the reloaded experts."""
    p = _placement_stub(monkeypatch)
    p._start_plan()
    p.inflight = (p.moes[0], [1, 0, 2, 3])
    p.pending = [(p.moes[0], [0, 1, 3, 2])]
    p.quiesce()
    assert p.events == ["plan", "finish"]
    assert p.inflight is None and p.planning is None and p.pending == []


def test_eplb_refuses_plans_that_differ_across_ranks(monkeypatch):
    """Every rank must apply the same plan (the P2P pairs and the renumbering depend on it). Under the real MAX
    all-reduce, a peer with a larger digest and one with a smaller digest are each caught by one half of the check;
    a rank whose planner failed makes every rank raise instead of hanging; equal digests queue the changed layers."""
    import threading

    import numpy as np

    from sglang.srt.models.inkling_common import inkling2_eplb as eplb

    def planned(p, result):
        thread = threading.Thread(target=lambda: None)
        thread.start()
        p.planning = (thread, result, 0)

    def plan():
        # loads as _start_plan's planner returns them: [layers, slots]
        return {"loads": np.array([[4, 1, 1, 4]]), "srcs": [[0, 3, 2, 1]]}

    def peer(offset=None, digest=None):
        # MAX all-reduce with one peer holding (d, -d): d = ours + offset, or a fixed digest
        def all_reduce(t, **kw):
            d = int(t[0]) + offset if digest is None else digest
            t.copy_(torch.maximum(t, torch.tensor([d, -d])))

        return all_reduce

    p = _placement_stub(monkeypatch)
    del p._collect_plan
    for offset in (1, -1):
        planned(p, plan())
        monkeypatch.setattr(eplb.dist, "all_reduce", peer(offset))
        with pytest.raises(RuntimeError, match="different placements"):
            p._collect_plan()
        assert p.pending == []
    planned(p, {"error": MemoryError()})
    monkeypatch.setattr(eplb.dist, "all_reduce", peer(digest=12345))
    with pytest.raises(RuntimeError, match="planning failed"):
        p._collect_plan()
    planned(p, plan())
    monkeypatch.setattr(
        eplb.dist, "all_reduce", peer(digest=-1)
    )  # the peer's planner failed
    with pytest.raises(RuntimeError, match="different placements"):
        p._collect_plan()
    planned(p, plan())
    monkeypatch.setattr(eplb.dist, "all_reduce", peer(offset=0))
    p._collect_plan()
    assert p.pending == [(p.moes[0], [0, 3, 2, 1])] and p.refits == 1


EPLB_EXPERTS, EPLB_TOPK, EPLB_HIDDEN, EPLB_WORLD = 16, 8, 32, 8


def _counting_gate(monkeypatch, rank):
    """An Inkling2Gate as InklingExpertPlacement leaves it on group rank `rank`, routed on CPU by route_topk's
    counts contract (+1 per routed (row, expert); with count_rows, only the step rows below it (partials' row i is
    step row count_first_row + i) and only when it reaches count_min_rows; the kernel's own checks are
    test_route_topk_counts_routed_rows and _only_real_rows)."""

    def route_topk(
        partials,
        bias,
        topk,
        route_scale,
        global_scale,
        counts=None,
        count_rows=None,
        count_min_rows=0,
        count_first_row=0,
        slot_map=None,  # the tie order is the kernel's (test_eplb_move_keeps_a_tied_winner)
    ):
        logits = partials.sum(0)
        ids = (logits.sigmoid() + bias).topk(topk, dim=1).indices.to(torch.int32)
        if counts is not None:
            live = ids
            if count_rows is not None:
                real = int(count_rows)
                below = max(real - count_first_row, 0)
                live = ids[:below] if real >= count_min_rows else ids[:0]
            counts += torch.bincount(live.flatten(), minlength=counts.numel()).int()
        return logits, ids, torch.full(ids.shape, 1.0 / topk)

    monkeypatch.setattr(moe, "route_topk", route_topk)
    config = SimpleNamespace(
        num_experts_per_tok=EPLB_TOPK,
        route_scale=1.0,
        n_routed_experts=EPLB_EXPERTS,
        hidden_size=EPLB_HIDDEN,
        use_gate_bias=True,
    )
    gate = moe.Inkling2Gate(config)
    gate.eplb_counts = torch.zeros(EPLB_EXPERTS, dtype=torch.int32)
    gate.eplb_counting = rank == 0
    return gate


@pytest.mark.parametrize(
    "rank, sp, below_min, counted",
    [
        (0, False, False, True),
        (0, False, True, False),
        (3, False, False, False),
        (0, True, False, True),
        (3, True, False, True),
        (3, True, True, False),
    ],
)
def test_eplb_gate_counts_sequence_parallel_blocks(
    monkeypatch, rank, sp, below_min, counted
):
    """Without SP every rank routes every row of the step and group rank 0 alone counts them, in steps of at least
    COUNT_MIN_TOKENS tokens. Under sequence-parallel prefill a rank routes only its block, about 1/world of the
    step, so every rank counts its block when the step (not the block) reaches COUNT_MIN_TOKENS; the refit's
    all-reduce sums the ranks."""
    from sglang.srt.models.inkling_common import inkling2_eplb as eplb

    gate = _counting_gate(monkeypatch, rank)
    tokens = eplb.COUNT_MIN_TOKENS - below_min
    rows = -(-tokens // EPLB_WORLD) if sp else tokens
    x = torch.randn(rows, EPLB_HIDDEN)
    if sp:
        gate(x, sp_tokens=tokens)
    else:
        gate(x)
    assert int(gate.eplb_counts.sum()) == (rows * EPLB_TOPK if counted else 0)


@contextmanager
def _forward_with_real_rows(real):
    """The forward context of a captured prefill graph: num_token_non_padded is the step's real row count (a device
    scalar), or None where the forward carries none."""
    bound = None if real is None else torch.tensor(real, dtype=torch.int32)
    ctx = ForwardContext(attn_backend=None, moe_num_token_non_padded=lambda: bound)
    with forward_context(ctx):
        yield


@pytest.mark.parametrize(
    "bucket_extra, real_offset",
    [
        (0, 0),  # a full bucket at the minimum
        (512, 108),  # real rows, then padding up to the next bucket
        (512, 0),  # exactly the minimum, padded
        (512, -1),  # one row under it: not counted
        (0, -1),  # MLP sync pads 8,191 input_ids to 8,192: not counted
        (0, -492),  # a smaller step in the minimum's own bucket: not counted
        (512, None),  # a forward with no row bound counts every row
    ],
)
def test_eplb_gate_counts_only_real_rows(monkeypatch, bucket_extra, real_offset):
    """A captured prefill graph routes its whole bucket, padding rows included, and MLP sync pads input_ids. The gate
    counts only the step's real rows, and only when they reach COUNT_MIN_TOKENS: the router counts exactly what
    on_forward_end adds to the refit's tokens, near the boundary and away from it."""
    from sglang.srt.models.inkling_common import inkling2_eplb as eplb

    minimum = eplb.COUNT_MIN_TOKENS
    bucket = minimum + bucket_extra
    real = bucket if real_offset is None else minimum + real_offset
    gate = _counting_gate(monkeypatch, rank=0)
    with _forward_with_real_rows(None if real_offset is None else real):
        gate(torch.randn(bucket, EPLB_HIDDEN))
    counted = int(gate.eplb_counts.sum()) // EPLB_TOPK
    assert counted == (real if real >= minimum else 0)

    p = _placement_stub(monkeypatch)
    p.started = True
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        input_ids=torch.empty(bucket),
        global_num_token_non_padded_cpu=real,
    )
    p.on_forward_end(batch)
    assert p.tokens == counted


def test_eplb_warm_counting_covers_the_real_rows_variant(monkeypatch):
    """The warm-up runs the counting router for a forward that carries the step's real rows and one that does not,
    at both row residues, so neither compiles on a request; the gate's counts are left as they were."""
    from sglang.srt.models.inkling_common import inkling2_eplb as eplb

    gate = _counting_gate(monkeypatch, rank=3)
    counts = gate.eplb_counts
    route_topk, seen = moe.route_topk, []

    def spy(partials, *args, **kwargs):
        seen.append((partials.shape[1], kwargs.get("count_rows") is not None))
        return route_topk(partials, *args, **kwargs)

    monkeypatch.setattr(moe, "route_topk", spy)
    placement = SimpleNamespace(moes=[SimpleNamespace(gate=gate)], device="cpu")
    eplb.InklingExpertPlacement._warm_counting(placement)
    minimum = eplb.COUNT_MIN_TOKENS
    assert sorted(seen) == [
        (minimum, False),
        (minimum, True),
        (minimum + 1, False),
        (minimum + 1, True),
    ]
    assert gate.eplb_counts is counts and not gate.eplb_counting
    assert int(counts.sum()) == 0


@pytest.mark.parametrize(
    "step_extra, real_offset",
    [
        (0, 0),  # a step at the minimum
        (3, 3),  # an eager step of T % world != 0 tokens: zero rows pad its last block
        (0, -1),  # a captured bucket at the minimum, one real row under it: not counted
        (512, 3),  # a larger captured bucket: real rows, then padding
        (512, -1),  # ... one real row under the minimum: not counted
        (-1, -1),  # under the minimum, padded rows reach it: not counted
    ],
)
def test_eplb_counts_sequence_parallel_prefill_steps(
    monkeypatch, step_extra, real_offset
):
    """sp_moe on every rank of one sequence-parallel prefill step, each gate routing only its rank's block, under the
    forward context of an eager or captured step with `real` real rows. The ranks count exactly the step's real rows,
    never padding (a captured bucket's, or the zero rows up to the block size), and only when those reach
    COUNT_MIN_TOKENS; their counts sum to what on_forward_end adds to the refit's tokens."""
    from sglang.srt.models import inkling2_hip
    from sglang.srt.models.inkling_common import inkling2_eplb as eplb
    from sglang.srt.models.inkling_common import inkling2_moe_aiter, inkling2_sp_hip

    # sp_moe's GPU kernels and collectives; none of them reads or writes the counts. The normed MoE input is the
    # rank's block of the step's rows.
    monkeypatch.setattr(
        inkling2_hip,
        "_normed_attn_res",
        lambda state, blocks, partial, *_: [partial[0]],
    )
    monkeypatch.setattr(
        inkling2_moe_aiter, "quantize_input", lambda experts, x: (x, x[:, :1])
    )
    monkeypatch.setattr(
        inkling2_moe_aiter,
        "forward",
        lambda experts, x, weights, ids, *_, **__: torch.zeros(len(ids), EPLB_HIDDEN),
    )
    layers = SimpleNamespace(
        all_gather_parts=lambda *parts: parts,
        reduce_scatter=lambda sums, halo_rows: sums,
    )
    minimum = eplb.COUNT_MIN_TOKENS
    tokens, real = minimum + step_extra, minimum + real_offset
    meta = SimpleNamespace(
        precomputed=dict(
            si=torch.zeros(tokens, dtype=torch.int64),
            safe_idx=None,
            cache_mask=None,
            cu=torch.tensor([0, tokens]),
        ),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        cache_indices=torch.zeros(1, dtype=torch.int32),
        track_conv_indices=None,
    )
    norm = SimpleNamespace(
        weight=None, pre_weight=None, eps=1e-6, output_dtype=torch.float32
    )
    attn_res = SimpleNamespace(
        is_block_boundary=lambda idx: False,
        mlp_queries={0: None},
        scaled_query=lambda kind, idx: None,
    )
    # Integer weights and rows give exact logits in any summation order, and distinct biases break ties, so a row
    # routes the same in a rank's block as in the whole step.
    weight = torch.randint(
        -2, 3, (EPLB_EXPERTS, EPLB_HIDDEN), generator=torch.Generator().manual_seed(0)
    ).float()
    bias = torch.arange(EPLB_EXPERTS) / 1024
    rows = torch.randint(
        0, 3, (tokens, EPLB_HIDDEN), generator=torch.Generator().manual_seed(1)
    ).float()
    total = torch.zeros(EPLB_EXPERTS, dtype=torch.int32)
    for rank in range(EPLB_WORLD):
        gate = _counting_gate(monkeypatch, rank)
        gate.weight.data.copy_(weight)
        gate.bias.data.copy_(bias)
        comms = SimpleNamespace(world=EPLB_WORLD, rank=rank, layers=layers)
        sp = inkling2_sp_hip._build_step(comms, tokens, meta, None, None)
        window = sp.window(rows)
        layer = SimpleNamespace(
            layer_id=0, mlp=SimpleNamespace(gate=gate, experts=None), mlp_norm=norm
        )
        state = SimpleNamespace(blocks=[], partial=window, attn_res=attn_res)
        with _forward_with_real_rows(real):
            inkling2_hip.sp_moe(layer, state, window, sp)
        counted = max(min(real - rank * sp.shard, sp.shard), 0)
        counted = counted if real >= minimum else 0
        assert int(gate.eplb_counts.sum()) == counted * EPLB_TOPK
        total += gate.eplb_counts

    ids = ((rows[:real] @ weight.T).sigmoid() + bias).topk(EPLB_TOPK, dim=1).indices
    expected = torch.bincount(ids.flatten(), minlength=EPLB_EXPERTS).int()
    assert torch.equal(total, expected if real >= minimum else 0 * expected)

    p = _placement_stub(monkeypatch)
    p.started = True
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        input_ids=torch.empty(tokens),
        global_num_token_non_padded_cpu=real,
    )
    p.on_forward_end(batch)
    assert p.tokens == int(total.sum()) // EPLB_TOPK


def _eplb_model(encoder_only=False):
    """Inkling2ForConditionalGeneration built through its constructor under --enable-eplb, its LLM and vision
    tower stand-ins without parameters (unpatched afterwards, so post_load_weights skips them)."""
    from sglang.srt.runtime_context import get_parallel
    from sglang.test.test_utils import published_topology

    config = SimpleNamespace(
        text_config=SimpleNamespace(hidden_size=64, num_layer_steps=1),
        vision_config=SimpleNamespace(),
    )
    with (
        published_topology(device="cpu", eplb_by_model=True, encoder_only=encoder_only),
        get_parallel().override(pp_group=SimpleNamespace(world_size=1)),
        patch("sglang.srt.models.inkling2.Inkling2CausalLLM", nn.Identity),
        patch("sglang.srt.models.inkling2_vision.Inkling2VisionEncoder", nn.Identity),
    ):
        target = Inkling2ForConditionalGeneration(config)
    assert target.eplb_by_model and target.expert_placement is None
    assert (target.llm is None) == encoder_only
    return target


def test_eplb_load_weights_quiesces_before_reading_a_tensor():
    """A reload first settles the expert placement (finishes the move in flight, drops plans), before any tensor
    is read or written."""
    events = []
    target = _eplb_model()
    target.expert_placement = SimpleNamespace(quiesce=lambda: events.append("quiesce"))

    def weights():
        events.append("read")
        yield from ()

    target.load_weights(weights())
    assert events == ["quiesce", "read"]


def test_eplb_refuses_a_direct_weight_update_between_launch_and_finish(monkeypatch):
    """A direct update writes parameters without load_weights: it cannot know which experts the slots hold after the
    moves, and a move launched but not applied copies its staged bytes over it. It is refused before writing."""
    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        WeightUpdater,
    )
    from sglang.srt.models.inkling_common import inkling2_eplb as eplb
    from sglang.test.test_utils import published_topology

    layer = nn.Module()  # one MoE layer's gate and two local expert slots
    layer.gate, layer.experts = nn.Module(), nn.Module()
    layer.gate.weight = nn.Parameter(torch.zeros(4, 1), requires_grad=False)
    layer.gate.bias = None
    for name in ("w13_weight", "w13_scale", "w2_weight", "w2_scale"):
        ones = torch.ones(2, 4, dtype=torch.int8)
        setattr(layer.experts, name, nn.Parameter(ones, requires_grad=False))
    layer.experts.num_global_experts, layer.experts.expert_slots = 4, None
    target = _eplb_model()
    target.llm = nn.ModuleList([layer])
    # no devices: no transfers to open, no stream to wait on, nothing to pin
    monkeypatch.setattr(
        eplb.InklingExpertPlacement,
        "_open_transfers",
        lambda self: setattr(self, "staging", torch.empty(0)),
    )
    stream = SimpleNamespace(wait_event=lambda _: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    group = SimpleNamespace(rank_in_group=0, world_size=2)
    monkeypatch.setattr(
        eplb,
        "create",
        lambda moes: eplb.InklingExpertPlacement(moes=[layer], group=group),
    )
    target.post_load_weights()
    # launched and not applied: the peer's expert (7s) is staged for local slot 1
    staged = [torch.full((4,), 7, dtype=torch.uint8) for _ in range(4)]
    target.expert_placement.inflight = (layer, [0, 2, 1, 3], [(1, staged)], None)

    updater = WeightUpdater(
        tp_rank=0,
        device="cpu",
        gpu_id=0,
        model_config=None,
        custom_weight_loaders={},
        get_model=lambda: target,
        update_model_fields=lambda *args, **kwargs: None,
        recapture_cuda_graph=lambda: None,
        get_model_runner=lambda: None,
    )
    new = torch.full((2, 4), 42, dtype=torch.int8)
    with (
        published_topology(device="cpu"),
        patch(
            "sglang.srt.weight_cache.utils.get_model",
            return_value=SimpleNamespace(weight_cache_mode="off"),
        ),
    ):
        ok, reason = updater.update_weights_from_tensor(
            [("llm.0.experts.w13_weight", new)], load_format="direct"
        )
    assert not ok and "--enable-eplb" in reason
    target.expert_placement._finish_layer()
    assert layer.experts.w13_weight[:, 0].tolist() == [1, 7]


@pytest.mark.parametrize("encoder_only", [False, True])
def test_eplb_controller_only_where_there_are_moe_layers(monkeypatch, encoder_only):
    """An encoder-only (EPD) server has no MoE layers to place: no controller; a language server builds one, once."""
    from sglang.srt.models.inkling_common import inkling2_eplb as eplb

    calls = []
    monkeypatch.setattr(eplb, "create", lambda moes: calls.append(moes) or "placement")
    target = _eplb_model(encoder_only=encoder_only)
    target.post_load_weights()
    target.post_load_weights()  # a reload keeps the controller
    assert calls == ([] if encoder_only else [[]])
    assert target.expert_placement == (None if encoder_only else "placement")


def test_eplb_create_names_what_it_needs(monkeypatch):
    """--enable-eplb never silently does nothing: create() raises naming each unmet condition."""
    from sglang.srt.models.inkling_common import inkling2_eplb as eplb

    monkeypatch.setattr(eplb, "InklingExpertPlacement", lambda moes, group: "placement")
    monkeypatch.setattr(eplb.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(eplb.dist, "get_world_size", lambda: 2)
    aiter = [SimpleNamespace(experts=SimpleNamespace(aiter_moe=object()))]

    def create(moes=aiter, moe_tp=1, ep=2, tp=2):
        parallel = SimpleNamespace(
            tp_group=SimpleNamespace(world_size=tp),
            moe_tp_size=moe_tp,
            moe_ep_size=ep,
            tp_size=tp,
        )
        monkeypatch.setattr(eplb, "get_parallel", lambda: parallel)
        return eplb.create(moes)

    assert create() == "placement"
    for kwargs, need in (
        (dict(moes=[]), "MoE layers"),
        (
            dict(moes=[SimpleNamespace(experts=SimpleNamespace(aiter_moe=None))]),
            "AITER path",
        ),
        (dict(moe_tp=2, ep=1), "pure expert parallelism"),
        (dict(ep=1, tp=1), "two expert-parallel ranks"),
        (dict(tp=4, ep=4), "whole world"),
    ):
        with pytest.raises(ValueError, match=need):
            create(**kwargs)


def test_stack_into_rows_keeps_reloads_visible():
    """Norm weights stacked after loading stay rows of the stack: a reload into a
    parameter (param.data.copy_) updates the stack, which captured graphs read."""
    from sglang.srt.models.inkling2 import _stack_into_rows

    params = [nn.Parameter(torch.full((4,), float(i))) for i in range(3)]
    stacked = _stack_into_rows(params)
    assert torch.equal(stacked, torch.arange(3.0)[:, None].expand(3, 4))
    params[2].data.copy_(torch.full((4,), 7.0))
    assert torch.equal(stacked[2], torch.full((4,), 7.0))
    assert params[1].data_ptr() == stacked[1].data_ptr()


@pytest.mark.parametrize("pre_affine", [False, True])
def test_rocm_prepare_loop_stacks_qkv_norms(pre_affine):
    """On ROCm, prepare_loop makes each global layer's q / k / v norm weights (and
    pre-weights) rows of one tensor, which the attention residual reads as a view;
    local layers are left alone."""
    from sglang.srt.models.inkling2 import Inkling2CausalLLM

    def norm(i):
        return SimpleNamespace(
            weight=nn.Parameter(torch.full((4,), float(i))),
            pre_weight=nn.Parameter(torch.full((4,), 10.0 + i)) if pre_affine else None,
        )

    glob = SimpleNamespace(
        is_local=False,
        q_input_norm=norm(0),
        k_input_norm=norm(1),
        v_input_norm=norm(2),
        _qkv_norm_weight=None,
    )
    local = SimpleNamespace(is_local=True, _qkv_norm_weight=None)
    llm = SimpleNamespace(
        layers=[local, glob], config=SimpleNamespace(loop_config=None)
    )
    with override_platform(is_hip=True, is_sm120=False):
        Inkling2CausalLLM.prepare_loop(llm)
    norms = (glob.q_input_norm, glob.k_input_norm, glob.v_input_norm)
    stacked = glob._qkv_norm_weight
    assert [n.weight.data_ptr() for n in norms] == [r.data_ptr() for r in stacked]
    if pre_affine:
        base = norms[0].pre_weight
        assert [n.pre_weight.data_ptr() for n in norms] == [
            base.data_ptr() + i * 4 * base.element_size() for i in range(3)
        ]
    assert local._qkv_norm_weight is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
