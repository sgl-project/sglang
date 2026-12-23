"""Check the official MiniMax M3.1 expert layout and NPU launch defaults."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.model_overrides import minimax_m3
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.arg_groups.serving_hook import handle_missing_default_values
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.quantization import minimax_m3_nvfp4 as npu
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=3, suite="extra-a-test-npu")


@pytest.mark.parametrize("projections", [1, 2])
def test_nvfp4_tp_shard(projections):
    # Low nibble is +1, high nibble is -1.5. Use two different block
    # scales per row and distinct global encode scales for gate and up.
    experts = 9
    packed = torch.full((experts, 2 * projections, 16), 0xB2, dtype=torch.uint8)
    scales = (
        torch.tensor([2.0, 4.0]).expand(*packed.shape[:2], 2).to(torch.float8_e4m3fn)
    )
    encode = (
        torch.arange(1, experts * projections + 1).float().reshape(experts, projections)
    )
    if projections == 1:
        encode = encode.flatten()

    actual = npu._decode_experts(packed, scales, encode)
    row = torch.tensor([2.0, -3.0] * 8 + [4.0, -6.0] * 8)
    divisor = encode.reshape(experts, projections).repeat_interleave(2, dim=1)
    torch.testing.assert_close(actual, (row / divisor.unsqueeze(-1)).bfloat16())


def test_nvfp4_moe_uses_w4a8_for_both_projections():
    from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
        NPUW4A8MXFP4MoEMethod,
    )

    with (
        patch.object(npu, "is_npu_arch35", return_value=True),
        patch.object(npu, "create_ascend_moe_runner") as create_runner,
    ):
        scheme = npu.NPUMiniMaxNvfp4MoE()
        scheme.create_moe_runner(torch.nn.Module(), Mock())
    for key in ("w13_kernel", "w2_kernel"):
        assert isinstance(create_runner.call_args.kwargs[key], NPUW4A8MXFP4MoEMethod)


def test_nvfp4_moe_preserves_gate_first_and_routes_mxfp8_activations():
    layer = torch.nn.Module()
    with patch.object(npu, "is_npu_arch35", return_value=True):
        scheme = npu.NPUMiniMaxNvfp4MoE()
    assert not scheme.load_up_proj_weight_first
    scheme.create_weights(
        layer,
        num_experts=1,
        hidden_size=64,
        intermediate_size_per_partition=64,
        params_dtype=torch.bfloat16,
        weight_loader=Mock(),
    )
    for prefix in ("w13", "w2"):
        getattr(layer, f"{prefix}_weight_packed").fill_(0x22)
        getattr(layer, f"{prefix}_weight_scale").copy_(
            torch.ones_like(getattr(layer, f"{prefix}_weight_scale"), dtype=torch.float)
        )
        setattr(layer, f"{prefix}_kernel", Mock())
    layer.w13_weight_global_scale.copy_(torch.tensor([[1.0, 2.0]]))
    layer.w2_weight_global_scale.fill_(4.0)

    scheme.process_weights_after_loading(layer)
    assert layer.moe_dispatch_dtype == "mxfp8"
    # With the MX kernels mocked, only the decoded projections should remain.
    assert set(dict(layer.named_parameters())) == {"w13_weight", "w2_weight"}
    assert torch.all(layer.w13_weight[:, :64] == 1.0)
    assert torch.all(layer.w13_weight[:, 64:] == 0.5)
    assert torch.all(layer.w2_weight == 0.25)
    for prefix in ("w13", "w2"):
        weight = getattr(layer, f"{prefix}_weight")
        assert weight.dtype == torch.bfloat16 and not weight.requires_grad
        kernel = getattr(layer, f"{prefix}_kernel")
        kernel.process_weights_after_loading.assert_called_once_with(layer, prefix)


@pytest.mark.parametrize("hidden_act", ["silu", "swigluoai"])
def test_nvfp4_moe_activation_follows_hidden_act(hidden_act):
    from sglang.srt.layers.moe.moe_runner import ascend
    from sglang.srt.layers.moe.utils import MoeA2ABackend
    from sglang.srt.models import minimax_m3 as model

    config = SimpleNamespace(
        num_local_experts=2,
        num_experts_per_tok=1,
        hidden_size=128,
        intermediate_size=64,
        scoring_func="sigmoid",
        hidden_act=hidden_act,
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
    )
    experts = Mock()
    with patch.multiple(
        model,
        get_moe_impl_class=Mock(return_value=experts),
        get_moe_a2a_backend=Mock(return_value=MoeA2ABackend.NONE),
        get_num_fused_shared_experts=Mock(return_value=0),
        get_exec=Mock(return_value=Mock(moe=Mock(ep_num_redundant_experts=0))),
        get_parallel=Mock(return_value=Mock(tp_size=1)),
        TopK=Mock(),
        ReplicatedLinear=Mock(),
    ):
        layer = model.MiniMaxM3MoE(config, layer_id=0)
    runner = SimpleNamespace(**experts.call_args.kwargs, swiglu_limit=None)
    kernel = ascend.NPUW4A8MXFP4MoEMethod(weight_prefix="w13")
    assert ascend._uses_fused_gmm1(kernel, runner) == (hidden_act == "silu")
    assert layer.experts._minimax_activation == (
        "swigluoai" if hidden_act == "swigluoai" else "swiglu"
    )


@pytest.mark.parametrize(
    "speculative_algorithm, target, draft, expected",
    [
        (None, None, None, None),
        ("DSPARK", None, None, "mxfp8"),
        ("DSPARK", "minimax_m3_nvfp4", None, "mxfp8"),
        ("DSPARK", None, "unquant", None),
        ("DSPARK", None, "fp8", "fp8"),
    ],
)
def test_nvfp4_npu_defaults(speculative_algorithm, target, draft, expected):
    args = ServerArgs(
        model_path="dummy",
        device="npu",
        quantization=target,
        speculative_algorithm=speculative_algorithm,
        speculative_draft_model_quantization=draft,
    )
    config = SimpleNamespace(
        architectures=["MiniMaxM3SparseForConditionalGeneration"],
        quantization_config={
            "quant_method": "mxfp8",
            "moe_quant_algo": "NVFP4",
            "moe_quant_format": "nvfp4-pack-quantized",
        },
    )
    platform = SimpleNamespace(is_npu=True, is_hip=False, is_blackwell=False)
    with (
        patch.object(minimax_m3, "get_platform", return_value=platform),
        envs.SGLANG_USE_MODELSCOPE.override(False),
        envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
        envs.SGLANG_SPEC_TP_SYNC.override("rng"),
    ):
        handle_missing_default_values(args)
        overrides = minimax_m3._minimax_m3_overrides(args, config)
        declare_resolution(args, "minimax_m3", **overrides)
    cfg = resolving_view(args)
    assert cfg.quantization == "minimax_m3_nvfp4"
    assert cfg.page_size == 128
    assert "moe_runner_backend" not in overrides
    assert cfg.speculative_draft_model_quantization == expected
    if draft is not None or not speculative_algorithm:
        assert "speculative_draft_model_quantization" not in overrides
    if speculative_algorithm:
        assert "speculative_draft_attention_backend" not in overrides
        assert cfg.speculative_draft_kv_cache_dtype == "bf16"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
