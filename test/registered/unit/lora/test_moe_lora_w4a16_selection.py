"""How lora_cutedsl picks its W4A16 NVFP4 provider, and what that provider admits."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.lora.moe.families import default_vendor, resolve_vendor
from sglang.srt.lora.moe.quant_info import MoeLoraNvFp4A16QuantInfo
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_E, _H, _I, _TOPK = 2, 128, 64, 4


def _layer(*, is_w4a16=False, w13_global=None, inter=_I, gated=True):
    slices = 2 if gated else 1
    if w13_global is None:
        w13_global = torch.tensor([[0.5, 0.5], [2.0, 2.0]])[:, :slices]

    def scale(rows, k):
        # Bytes that do not repeat across experts or rows: a mix-up must show.
        gen = torch.Generator().manual_seed(rows * 1000 + k)
        return torch.randint(
            0, 256, (_E, rows, k // 16), generator=gen, dtype=torch.uint8
        )

    return SimpleNamespace(
        quant_method=SimpleNamespace(
            quant_config=SimpleNamespace(
                is_w4a16=is_w4a16, use_per_token_activation=False
            )
        ),
        moe_runner_config=SimpleNamespace(top_k=_TOPK, is_gated=gated),
        num_local_experts=_E,
        intermediate_size_per_partition=inter,
        hidden_size=_H,
        w13_weight=torch.zeros(_E, slices * inter, _H // 2, dtype=torch.int8),
        w13_weight_scale=scale(slices * inter, _H),
        w13_weight_scale_2=w13_global,
        w13_input_scale=torch.tensor([0.25]),
        w2_weight=torch.zeros(_E, _H, inter // 2, dtype=torch.int8),
        w2_weight_scale=scale(_H, inter),
        w2_weight_scale_2=torch.tensor([1.0, 4.0]),
        w2_input_scale=torch.tensor([0.5]),
    )


def test_w4a16_is_opt_in_under_lora_cutedsl_only():
    w4a4, w4a16 = _layer(), _layer(is_w4a16=True)
    assert default_vendor("nvfp4") == "marlin"
    assert envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.default is False
    with envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.override(False):
        assert resolve_vendor("nvfp4", "cutedsl", w4a4) == "cutedsl"
        assert resolve_vendor("nvfp4", "cutedsl", w4a16) == "cutedsl_w4a16"
        assert resolve_vendor("nvfp4", "marlin", w4a16) == "marlin"
        assert resolve_vendor("bf16", "marlin", w4a4) == "cutedsl"
        with pytest.raises(NotImplementedError, match="lora_marlin or lora_cutedsl"):
            resolve_vendor("nvfp4", "triton", w4a16)
    with envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.override(True):
        assert resolve_vendor("nvfp4", "cutedsl", w4a4) == "cutedsl_w4a16"
        assert resolve_vendor("nvfp4", "marlin", w4a4) == "marlin"
        assert resolve_vendor("mxfp4", "cutedsl", w4a4) == "cutedsl"
        assert resolve_vendor("mxfp8", "cutedsl", w4a4) == "cutedsl"
        assert resolve_vendor("bf16", "cutedsl", w4a4) == "cutedsl"


def test_model_overrides_accept_lora_runners_for_mixed_w4a16_checkpoints():
    from sglang.srt.arg_groups.model_overrides.nemotron_h import _nemotron_h_overrides
    from sglang.srt.arg_groups.model_overrides.qwen3_moe import (
        _qwen3_moe_family_overrides,
    )
    from sglang.srt.runtime_context import override_platform

    quant_cfg = {
        "quant_method": "modelopt_mixed",
        "quantized_layers": {
            "model.layers.0.mlp.experts.0": {"quant_algo": "W4A16_NVFP4"}
        },
    }
    qwen_hf = SimpleNamespace(
        architectures=["Qwen3_5MoeForConditionalGeneration"],
        quantization_config=quant_cfg,
    )
    nemo_hf = SimpleNamespace(
        architectures=["NemotronHForCausalLM"],
        mlp_hidden_act="relu2",
        quantization_config=quant_cfg,
    )

    def qwen(backend, a2a="none"):
        args = SimpleNamespace(
            quantization="modelopt_mixed",
            _quantization_explicitly_unset=False,
            moe_runner_backend=backend,
            moe_a2a_backend=a2a,
        )
        return _qwen3_moe_family_overrides(args, qwen_hf)

    def nemo(backend):
        args = SimpleNamespace(
            quantization="modelopt_mixed",
            moe_runner_backend=backend,
            moe_a2a_backend="none",
            attention_backend="flashinfer",
            prefill_attention_backend=None,
            decode_attention_backend=None,
            speculative_algorithm=None,
            enable_eplb=False,
            ep_num_redundant_experts=0,
            init_expert_location="trivial",
            _model_config=SimpleNamespace(
                quantization="modelopt_mixed", hf_config=nemo_hf
            ),
        )
        return _nemotron_h_overrides(args, nemo_hf)

    with override_platform(is_sm100=True, is_blackwell=True):
        for backend in ("lora_marlin", "lora_cutedsl"):
            assert qwen(backend) == {}
            assert "moe_runner_backend" not in nemo(backend)
        for overrides in (qwen, nemo):
            with pytest.raises(ValueError, match="W4A16_NVFP4 MoE layers require"):
                overrides("lora_triton")
        with pytest.raises(ValueError, match="W4A16_NVFP4 MoE layers require"):
            qwen("lora_cutedsl", a2a="deepep")
    # lora_marlin also serves these checkpoints off SM100.
    with override_platform(is_sm100=False, is_blackwell=False):
        assert "moe_runner_backend" not in nemo("lora_marlin")


def test_quant_info_takes_one_global_scale_per_expert_and_refuses_untied():
    info = MoeLoraNvFp4A16QuantInfo.from_layer(_layer())
    assert info.top_k == _TOPK
    assert torch.equal(info.w13_global_scale, torch.tensor([0.5, 2.0]))
    assert torch.equal(info.w2_global_scale, torch.tensor([1.0, 4.0]))
    relu2 = MoeLoraNvFp4A16QuantInfo.from_layer(
        _layer(gated=False, w13_global=torch.tensor([0.25, 0.75]))
    )
    assert torch.equal(relu2.w13_global_scale, torch.tensor([0.25, 0.75]))
    # One alpha per expert cannot carry two scales: the up half would be wrong.
    untied = torch.tensor([[0.5, 0.5], [2.0, 2.5]])
    with pytest.raises(NotImplementedError, match="1 of 2 local experts") as exc:
        MoeLoraNvFp4A16QuantInfo.from_layer(_layer(w13_global=untied))
    assert "lora_marlin" not in str(exc.value)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
