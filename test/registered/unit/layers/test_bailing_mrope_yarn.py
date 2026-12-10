"""Bailing VideoRoPE with YaRN must keep the language model's MLA RoPE on text."""

import copy
import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
from sglang.srt.configs.bailing_moe_v2 import BailingMM2Config
from sglang.srt.configs.model_config import ModelConfig, compute_mla_mscale_scaling
from sglang.srt.layers.rotary_embedding import (
    bailing_mrope,
    base,
    factory,
    rope_variant,
)
from sglang.srt.layers.rotary_embedding.bailing_mrope import (
    BailingMRotaryEmbedding,
    YaRNScalingBailingMRotaryEmbedding,
)
from sglang.srt.layers.rotary_embedding.factory import get_rope
from sglang.srt.layers.rotary_embedding.rope_variant import (
    DeepseekScalingRotaryEmbedding,
)
from sglang.srt.layers.rotary_embedding.yarn import deepseek_yarn_inv_freq
from sglang.srt.models.bailing_moe_v3 import (
    DsV3MLA,
    isolate_bailing_video_rope,
    resolve_bailing_mla_rope,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import published_topology

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")
register_cpu_ci(est_time=10, suite="base-a-test-cpu")

THETA = 6000000
SECTION = [8, 12, 12]
YARN = dict(
    factor=4,
    original_max_position_embeddings=262144,
    beta_fast=32,
    beta_slow=1,
    mscale=1,
    mscale_all_dim=0,
)
DTYPE = torch.float32


@pytest.fixture(autouse=True)
def rotary_runtime(monkeypatch):
    monkeypatch.setattr(factory, "_ROPE_DICT", {})
    if not torch.cuda.is_available():
        monkeypatch.setattr(base, "_is_cpu", True)
        monkeypatch.setattr(rope_variant, "get_device", lambda: "cpu")
        monkeypatch.setattr(bailing_mrope, "get_device", lambda: "cpu")
    with published_topology(device="cuda" if torch.cuda.is_available() else "cpu"):
        yield


@pytest.mark.parametrize("mode", ["DECODE", "TARGET_VERIFY"])
def test_bailing_fp8_trtllm_applies_rotary_before_quantization(mode):
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla

    attention = DsV3MLA.__new__(DsV3MLA)
    torch.nn.Module.__init__(attention)
    attention.current_attention_backend = "trtllm_mla"
    batch = SimpleNamespace(forward_mode=getattr(ForwardMode, mode))
    with patch.object(
        forward_mla,
        "get_attn_backend",
        return_value=SimpleNamespace(data_type=torch.float8_e4m3fn),
    ):
        # Ordinary text RoPE retains the FP8 fused path.
        attention.rotary_emb = DeepseekScalingRotaryEmbedding(
            8, 8, 32, THETA, False, 1.0, DTYPE, device="cpu"
        )
        assert attention._fuse_rope_for_trtllm_mla(batch)
        for rope_type in ("default", "deepseek_yarn"):
            rope = get_rope(
                8,
                8,
                32,
                THETA,
                False,
                dict(
                    rope_type=rope_type,
                    factor=2.0,
                    original_max_position_embeddings=32,
                    mrope_section=[2, 1, 1],
                    video_rope=True,
                ),
                DTYPE,
            )
            attention.rotary_emb = rope
            assert rope.position_start < 0
            assert not attention._fuse_rope_for_trtllm_mla(batch)


def test_key_only_rotary_launch_masks_the_empty_head_dimension():
    from sglang.kernels.ops.attention import rotary_triton

    launches = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append((grid, args, kwargs))

            return launch

    key = torch.zeros(3, 64)
    with patch.object(rotary_triton, "_triton_ernie45_rope_qk_fused", Kernel()):
        rotary_triton.triton_ernie45_rope_fused_inplace(
            key,
            key[:, :0],
            torch.zeros(32, 64),
            torch.zeros(3, 3, dtype=torch.int64),
            [12, 12, 8],
            64,
            64,
            False,
            match_cuda_rope=True,
        )
    grid, args, kwargs = launches[0]
    assert grid == (3,)
    assert args[0] is key and args[1].numel() == 0
    assert kwargs["n_qh"] == kwargs["pad_n_qh"] == 1
    assert kwargs["n_kh"] == 0 and kwargs["pad_n_kh"] == 1
    assert kwargs["match_cuda_rope"]


def _run_dsv3_mla(params, skip_rope=False):
    seen = {}
    parent_init = DeepseekV2AttentionMLA.__init__

    def parent(module, config, *args, **kwargs):
        seen["parent_scaling"] = args[8]
        parent_init(module, config, *args, **kwargs)

    def capture(*args, rope_scaling, **kwargs):
        seen["rope_type"] = rope_scaling["rope_type"]
        return torch.nn.Identity()

    group = SimpleNamespace(world_size=1, rank_in_group=0, cpu_group=None)
    config = BailingHybridConfig(hidden_size=128, num_attention_heads=2)
    with (
        get_parallel().override(tp_group=group, attn_tp_group=group),
        torch.device("meta"),
        patch.object(DeepseekV2AttentionMLA, "__init__", parent),
        patch(
            "sglang.srt.models.deepseek_v2.get_rope_wrapper",
            return_value=torch.nn.Identity(),
        ),
        patch("sglang.srt.models.bailing_moe_v3.get_rope", side_effect=capture),
    ):
        DsV3MLA(
            config,
            128,
            2,
            128,
            64,
            128,
            None,
            512,
            rope_theta=THETA,
            rope_scaling=params,
            max_position_embeddings=1048576,
            skip_rope=skip_rope,
        )
    return seen["parent_scaling"], seen.get("rope_type")


def _pair(orig, factor, dtype=DTYPE, **kw):
    yarn = {**dict(beta_fast=32, beta_slow=1, mscale=1, mscale_all_dim=0), **kw}
    text = DeepseekScalingRotaryEmbedding(
        64, 64, orig, THETA, False, factor, dtype, **yarn
    )
    video = YaRNScalingBailingMRotaryEmbedding(
        64,
        64,
        orig,
        THETA,
        False,
        factor,
        dtype,
        mrope_section=SECTION,
        video_rope=True,
        **yarn,
    )
    return text, video


def _rows(rope, positions):
    index = torch.as_tensor(positions) - rope.position_start
    return rope.cos_sin_cache[index.to(rope.cos_sin_cache.device)]


def test_dsv3_mla_video_rope_isolation():
    video = lambda **p: dict(
        p, rope_theta=THETA, mrope_section=SECTION, video_rope=True
    )

    # Default VideoRoPE with leftover YaRN keys must not scale.
    default_params = video(rope_type="default", **dict(YARN, mscale_all_dim=1))
    parent_view, rope_type = _run_dsv3_mla(default_params)
    assert rope_type == "default"
    assert compute_mla_mscale_scaling(parent_view, 0.125) == 0.125

    # YaRN VideoRoPE resolves to deepseek_yarn without mutating the VL config.
    yarn_params = video(rope_type="yarn", **dict(YARN, mscale_all_dim=1))
    original = dict(yarn_params)
    parent_view, rope_type = _run_dsv3_mla(yarn_params)
    assert rope_type == "deepseek_yarn"
    assert yarn_params == original
    text_ref = {
        k: v for k, v in yarn_params.items() if k not in ("mrope_section", "video_rope")
    }
    text_ref["rope_type"] = "deepseek_yarn"
    assert compute_mla_mscale_scaling(parent_view, 0.125) == compute_mla_mscale_scaling(
        text_ref, 0.125
    )

    # skip_rope skips VideoRoPE construction; text default resolves to None.
    assert _run_dsv3_mla(yarn_params, skip_rope=True)[1] is None
    assert resolve_bailing_mla_rope(
        SimpleNamespace(
            rope_parameters=dict(rope_type="default", rope_theta=THETA, **YARN)
        )
    ) == (THETA, None)
    text_only = dict(rope_type="yarn", rope_theta=THETA, **YARN)
    assert isolate_bailing_video_rope(text_only) is text_only


def test_factory_selects_yarn_and_plain_variants():
    video = dict(
        YARN,
        rope_type="deepseek_yarn",
        original_max_position_embeddings=4096,
        mrope_section=SECTION,
        video_rope=True,
    )
    rope = get_rope(64, 64, 16384, THETA, False, video, DTYPE)
    assert isinstance(rope, YaRNScalingBailingMRotaryEmbedding)
    assert get_rope(64, 64, 16384, THETA, False, dict(video), DTYPE) is rope
    assert rope.position_start == -16384
    assert rope.mrope_section == [12, 12, 8]

    text = {k: v for k, v in video.items() if k not in ("mrope_section", "video_rope")}
    assert (
        type(get_rope(64, 64, 16384, THETA, False, text, DTYPE))
        is DeepseekScalingRotaryEmbedding
    )
    plain = dict(rope_type="deepseek_yarn", mrope_section=SECTION, video_rope=True)
    assert (
        type(get_rope(64, 64, 4096, THETA, False, plain, DTYPE))
        is DeepseekScalingRotaryEmbedding
    )
    native = dict(plain, rope_type="default", **YARN)
    native_rope = get_rope(
        64, 64, 4096, THETA, False, isolate_bailing_video_rope(native), DTYPE
    )
    assert type(native_rope) is BailingMRotaryEmbedding
    assert native_rope.scaling_factor == 1.0


def test_legacy_mm2_preserves_explicit_yarn():
    config = BailingMM2Config(
        llm_config={
            "rope_scaling": dict(
                rope_type="yarn",
                factor=4.0,
                original_max_position_embeddings=256,
                beta_fast=16,
                beta_slow=2,
                attn_factor=1.25,
            )
        },
        mrope_section=SECTION,
    )
    params = config.llm_config.rope_parameters
    assert params["rope_type"] == "default" and params["video_rope"]
    rope = get_rope(64, 64, 1024, THETA, False, params, DTYPE)
    expected = BailingMRotaryEmbedding(
        64,
        64,
        1024,
        THETA,
        False,
        DTYPE,
        mrope_section=SECTION,
        video_rope=True,
        scaling_factor=4,
        original_max_position_embeddings=256,
        beta_fast=16,
        beta_slow=2,
        attn_factor=1.25,
    )
    assert rope.scaling_factor == 4 and rope.original_max_position_embeddings == 256
    torch.testing.assert_close(
        rope._compute_inv_freq(THETA), expected._compute_inv_freq(THETA)
    )
    torch.testing.assert_close(
        _rows(rope, [-100, 0, 300]), _rows(expected, [-100, 0, 300])
    )


def test_yarn_cache_matches_1d_mirrors_negative_and_grows():
    text, video = _pair(orig=1024, factor=4, attn_factor=1.25, mscale=0.707)
    n = text.cos_sin_cache.shape[0]
    start = -video.position_start
    rows = video.cos_sin_cache[start : start + n]
    torch.testing.assert_close(rows, text.cos_sin_cache, rtol=1e-6, atol=1e-7)

    pos_idx = torch.tensor([1, 7, 1000, 4095])
    pos, neg = _rows(video, pos_idx), _rows(video, -pos_idx)
    torch.testing.assert_close(neg[:, :32], pos[:, :32], rtol=0, atol=1e-6)
    torch.testing.assert_close(neg[:, 32:], -pos[:, 32:], rtol=0, atol=1e-6)

    # Growth past initial cache keeps negative origin and YaRN frequencies.
    _, grown_rope = _pair(orig=256, factor=4)
    old_start = grown_rope.position_start
    grown_rope._ensure_cos_sin_cache_length(10000)
    assert grown_rope.position_start == old_start
    device = grown_rope.cos_sin_cache.device
    inv = deepseek_yarn_inv_freq(
        base=THETA,
        rotary_dim=64,
        max_position_embeddings=256,
        scaling_factor=4,
        beta_fast=32,
        beta_slow=1,
        extrapolation_factor=1,
        device=device,
    )
    grown = [4096, 8192, 19999]
    freqs = torch.einsum(
        "i,j -> ij", torch.tensor(grown, dtype=torch.float32, device=device), inv
    )
    expected = torch.cat((freqs.cos(), freqs.sin()), dim=-1) * grown_rope.mscale
    torch.testing.assert_close(_rows(grown_rope, grown), expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize("storage", ["checkpoint", "override"])
def test_yarn_config_reaches_target_and_nextn_isolated(tmp_path, storage):
    config = {
        "model_type": "bailing_moe_v3_vl",
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "torch_dtype": "bfloat16",
        "mrope_section": SECTION,
        "text_config": {
            "num_hidden_layers": 4,
            "num_nextn_predict_layers": 1,
            "max_position_embeddings": 262080,
            "rope_theta": THETA,
        },
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        },
    }
    rope = dict(
        YARN,
        rope_type="yarn",
        rope_theta=THETA,
        partial_rotary_factor=0.5,
        mrope_section=SECTION,
        video_rope=True,
    )
    request = {
        "text_config": {"max_position_embeddings": 1048576},
        "rope_scaling": rope,
    }
    if storage == "checkpoint":
        config["text_config"].update(request.pop("text_config"))
        config.update(request)
        request = {}
    (tmp_path / "config.json").write_text(json.dumps(config))
    args = dict(
        model_path=str(tmp_path),
        trust_remote_code=False,
        model_override_args=json.dumps(request),
    )
    target = ModelConfig(**args)
    draft = ModelConfig(**args, is_draft_model=True, speculative_algorithm="NEXTN")
    before = copy.deepcopy(target.hf_text_config.rope_parameters)
    assert draft.hf_text_config.rope_parameters == before
    assert (
        draft.hf_text_config.rope_parameters
        is not target.hf_text_config.rope_parameters
    )
    for model in (target, draft):
        assert model.context_len == 1048576
        assert all(
            model.hf_text_config.rope_parameters[k] == v for k, v in rope.items()
        )
        assert model.model_is_mrope


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
def test_cuda_text_forward_matches_1d_mla_rope_bitwise():
    text, video = _pair(orig=262144, factor=4, dtype=torch.bfloat16)
    gen = torch.Generator(device="cuda").manual_seed(3)
    positions = torch.randint(0, 1048576, (256,), device="cuda", generator=gen)
    positions[:4] = torch.tensor([0, 262144, 1040000, 1048575], device="cuda")
    query = torch.randn(
        256, 4, 192, dtype=torch.bfloat16, device="cuda", generator=gen
    )[..., 128:]
    key = torch.randn(256, 1, 576, dtype=torch.bfloat16, device="cuda", generator=gen)[
        ..., 512:
    ]
    a, b = text(positions, query.clone(), key.clone())
    c, d = video(positions.expand(3, -1), query.clone(), key.clone())
    assert torch.equal(a, c)
    assert torch.equal(b, d)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
