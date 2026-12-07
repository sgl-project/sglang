import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import pytest
import torch
from torch import nn

from sglang.srt.arg_groups.model_overrides.bailing_moe_v3 import (
    _bailing_moe_v3_vl_nextn_overrides,
)
from sglang.srt.configs.bailing_hybrid import BailingHybridConfig, BailingMoeV3VLConfig
from sglang.srt.configs.hybrid_arch import hybrid_kda_config
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.moe import MoeA2ABackend, MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner import deep_gemm
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
    _swiglu_silu_clamp_mul,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models.bailing_moe_nextn import BailingMoeForCausalLMNextN
from sglang.srt.models.bailing_moe_v3 import _reject_unverified_ue8m0_deep_gemm
from sglang.srt.runtime_context import get_flags, get_parallel, override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture
def checkpoint(tmp_path):
    config = {
        "model_type": "bailing_moe_v3_vl",
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "torch_dtype": "bfloat16",
        "mrope_section": [8, 12, 12],
        "text_config": {
            "num_hidden_layers": 42,
            "num_nextn_predict_layers": 1,
            "hidden_size": 2560,
            "num_attention_heads": 32,
            "q_lora_rank": None,
            "layer_group_size": 6,
            "first_k_dense_replace": 2,
            "num_experts": 512,
            "moe_intermediate_size": 768,
            "moe_shared_expert_intermediate_size": 768,
            "moe_router_enable_expert_bias": True,
            "score_function": "sigmoid",
            "short_conv_kernel_size": 4,
            "mtp_use_kda": False,
            "gated_attention_proj_granularity_type": "head_wise",
            "expert_swiglu_limit_list": [4] * 42,
            "share_expert_swiglu_limit_list": [7] * 42,
        },
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": ["model.visual", "lm_head"],
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return str(tmp_path)


def test_nextn_projection_and_fp8_gate_load(checkpoint):
    group = SimpleNamespace(world_size=2, rank_in_group=1, cpu_group=None)
    pp = SimpleNamespace(
        world_size=1, rank_in_group=0, is_first_rank=True, is_last_rank=True
    )
    with (
        published_topology(
            device="cpu",
            tp_size=2,
            moe_runner_backend="triton",
            disable_shared_experts_fusion=True,
        ),
        get_parallel().override(
            tp_rank=1,
            attn_tp_rank=1,
            moe_tp_rank=1,
            pp_group=pp,
            tp_group=group,
            attn_tp_group=group,
            moe_tp_group=group,
        ),
        set_default_torch_dtype(torch.bfloat16),
    ):
        target = ModelConfig(checkpoint, trust_remote_code=False)
        before = target.hf_config.to_dict()
        draft_cfg = ModelConfig(
            checkpoint,
            trust_remote_code=False,
            is_draft_model=True,
            speculative_algorithm="NEXTN",
        )
        assert target.hf_config.to_dict() == before
        assert draft_cfg.hf_config.architectures == ["BailingMoeForCausalLMNextN"]
        assert draft_cfg.hf_text_config.full_attention_layer_ids == [0]
        assert draft_cfg.hf_text_config.linear_layer_ids == []
        assert not draft_cfg.is_multimodal and draft_cfg.model_is_mrope
        assert (
            "model.layers.42.eh_proj"
            in draft_cfg.hf_quant_config["modules_to_not_convert"]
        )
        assert (
            "model.layers.42.eh_proj"
            not in target.hf_quant_config["modules_to_not_convert"]
        )

        config = draft_cfg.hf_config
        with (
            torch.device("meta"),
            patch(
                "sglang.srt.models.deepseek_v2.get_rope_wrapper",
                return_value=nn.Identity(),
            ),
            patch(
                "sglang.srt.models.bailing_moe_v3.get_rope", return_value=nn.Identity()
            ),
        ):
            draft = BailingMoeForCausalLMNextN(
                config, Fp8Config.from_config(config.quantization_config)
            )
        assert draft.model.eh_proj.weight.dtype == torch.bfloat16
        assert not hasattr(draft.model.eh_proj, "weight_scale_inv")
        assert draft.model.decoder.mlp.expert_swiglu_limit is None
        assert draft.model.decoder.mlp.share_expert_swiglu_limit is None

        attention = draft.model.decoder.attention
        gate = attention.g_proj
        assert gate.weight.dtype == torch.float8_e4m3fn
        assert gate.weight.shape == (32, 2560) and gate.weight_scale_inv.shape == (
            1,
            20,
        )
        for name in ("weight", "weight_scale_inv"):
            param = nn.Parameter(
                torch.zeros_like(getattr(gate, name), device="cpu"), requires_grad=False
            )
            param.weight_loader = gate.weight_loader
            setattr(gate, name, param)
        weight = (torch.arange(32).float()[:, None].expand(32, 2560) / 16).to(
            torch.float8_e4m3fn
        )
        scale = torch.arange(1, 21, dtype=torch.float32).reshape(1, 20) / 20
        with patch.object(draft, "post_load_weights"):
            draft.load_weights(
                iter(
                    [
                        ("model.layers.42.attention.g_proj.weight_scale_inv", scale),
                        ("model.layers.42.attention.g_proj.weight", weight),
                    ]
                )
            )
        inputs = torch.full((2, 2560), 1 / 2560, dtype=torch.bfloat16)

        def cpu_gate(layer, x, bias=None):
            deq = layer.weight.float() * layer.weight_scale_inv.repeat_interleave(
                128, 1
            )
            return (x.float() @ deq.T).to(x.dtype)

        with patch.object(gate.quant_method, "apply", side_effect=cpu_gate):
            result = attention._forward_gated(inputs)
        torch.testing.assert_close(
            result, cpu_gate(gate, inputs)[:, 16:].float().sigmoid().to(inputs.dtype)
        )


@pytest.mark.parametrize("quantization", ["absent", None])
def test_unquantized_nextn_config_initializes(checkpoint, quantization):
    path = Path(checkpoint) / "config.json"
    data = json.loads(path.read_text())
    if quantization == "absent":
        del data["quantization_config"]
    else:
        data["quantization_config"] = quantization
    path.write_text(json.dumps(data))
    with published_topology(device="cpu"):
        target = ModelConfig(checkpoint, trust_remote_code=False)
        before = target.hf_config.to_dict()
        draft = ModelConfig(
            checkpoint,
            trust_remote_code=False,
            is_draft_model=True,
            speculative_algorithm="NEXTN",
        )
    assert target.hf_config.to_dict() == before
    assert draft.hf_config.architectures == ["BailingMoeForCausalLMNextN"]
    assert draft.hf_config.for_nextn_model and draft.hf_config.is_vl_nextn
    assert draft.hf_config.full_attention_layer_ids == [0]
    assert draft.hf_quant_config == {}
    assert getattr(draft.hf_config, "quantization_config", None) is None


@pytest.mark.parametrize("schedule", [6, 1, [1, 0, 1], [0, 0, 0]])
@pytest.mark.parametrize("wrapped", [False, True])
def test_bailing_hybrid_classification_cached_per_model(schedule, wrapped):
    text = BailingHybridConfig(
        num_hidden_layers=3, layer_group_size=schedule, short_conv_kernel_size=4
    )
    target = ModelConfig.__new__(ModelConfig)
    target.hf_config = BailingMoeV3VLConfig(text_config=text) if wrapped else text
    expected = bool(text.linear_layer_ids)
    assert (hybrid_kda_config(target) is text) == expected
    with patch.object(
        BailingHybridConfig,
        "layers_block_type",
        new_callable=PropertyMock,
        side_effect=AssertionError("schedule rebuilt"),
    ):
        for _ in range(3):
            assert (hybrid_kda_config(target) is text) == expected

    draft = ModelConfig.__new__(ModelConfig)
    wrapper = BailingMoeV3VLConfig(text_config=text)
    draft.hf_config = wrapper.get_nextn_config()
    assert hybrid_kda_config(draft) is None
    assert target.bailing_has_linear_layers == expected


def test_sm100_vl_nextn_defaults_to_trtllm_mla_page64():
    args = ServerArgs(model_path="dummy", speculative_algorithm="NEXTN")
    with override_platform(is_sm100=True):
        assert _bailing_moe_v3_vl_nextn_overrides(args, None) == {
            "speculative_draft_attention_backend": "trtllm_mla",
            "page_size": 64,
        }
    with override_platform(is_sm100=False):
        assert _bailing_moe_v3_vl_nextn_overrides(args, None) == {}


@pytest.mark.parametrize(
    "ue8m0, use_mxfp8, width, runner, a2a, rejected",
    [
        (True, False, 1280, MoeRunnerBackend.DEEP_GEMM, MoeA2ABackend.NONE, True),
        (True, False, 1280, MoeRunnerBackend.AUTO, MoeA2ABackend.DEEPEP, True),
        (True, False, 1280, MoeRunnerBackend.AUTO, MoeA2ABackend.NONE, False),
        (False, False, 1280, MoeRunnerBackend.AUTO, MoeA2ABackend.DEEPEP, False),
        (True, False, 1024, MoeRunnerBackend.DEEP_GEMM, MoeA2ABackend.NONE, False),
        (True, True, 1280, MoeRunnerBackend.DEEP_GEMM, MoeA2ABackend.NONE, False),
    ],
)
def test_ue8m0_deep_gemm_rejection_policy(
    ue8m0, use_mxfp8, width, runner, a2a, rejected
):
    quant_config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        use_mxfp8=use_mxfp8,
        weight_block_size=None if use_mxfp8 else [128, 128],
    )
    with (
        patch.object(deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
        patch.object(deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", ue8m0),
        get_flags().moe.override(runner_backend=runner, a2a_backend=a2a),
    ):
        method = Fp8MoEMethod(quant_config)
        method.create_moe_runner(layer=None, moe_runner_config=MoeRunnerConfig())
        resolved = method.get_moe_runner_backend(layer=None)
        ctx = (
            pytest.raises(NotImplementedError, match="--moe-runner-backend triton")
            if rejected
            else nullcontext()
        )
        with ctx:
            _reject_unverified_ue8m0_deep_gemm(
                quant_method=method,
                runner_backend=resolved,
                intermediate_size_per_partition=width,
            )


def test_deep_gemm_limit_only_clamp_matches_triton():
    x = torch.linspace(-12.0, 12.0, 4 * 512).reshape(4, 512)
    x = torch.cat((x, x.flip(-1)), dim=-1)
    out = torch.empty(4, 512)
    deep_gemm._silu_and_mul_clamp(x, out, 7.0)
    torch.testing.assert_close(out, _swiglu_silu_clamp_mul.__wrapped__(x, 7.0))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
