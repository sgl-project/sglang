# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ModelOpt mixed-precision routed-expert NVFP4 detection,
loader/config routing parity, and MegaMoE NVFP4 no-fallback weight marking."""

from __future__ import annotations

import json
import sys
import types
from types import SimpleNamespace as NS

import pytest
import torch

from sglang.srt.configs.quant_utils import has_modelopt_mixed_nvfp4_experts
from sglang.srt.layers.moe import mega_moe
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4FusedMoEMethod,
    _routed_expert_quant_algos,
)
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.model_loader.weight_utils import LoadFormat, _get_quant_config
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _check(cond: bool, msg: str = "") -> None:
    """Assertion helper that stays active under ``python -O``."""
    if not cond:
        raise AssertionError(msg)


def _check_eq(actual, expected, msg: str = "") -> None:
    if actual != expected:
        prefix = f"{msg}: " if msg else ""
        raise AssertionError(f"{prefix}expected {expected!r}, got {actual!r}")


def test_routed_expert_quant_algos_preserves_unquantized_and_malformed_entries():
    # Pure NVFP4 routed experts (case-insensitive / padded) ignore shared_experts.
    nvfp4_layers = {
        "model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"},
        "model.layers.3.mlp.experts.1.up_proj": {"quant_algo": " nvfp4 "},
        "model.layers.3.mlp.shared_experts.gate_proj": {"quant_algo": "FP8"},
        "model.layers.3.mlp.shared_expert.down_proj": {"quant_algo": "FP8"},
    }
    _check_eq(_routed_expert_quant_algos(nvfp4_layers), {"NVFP4"})

    # Mixed quantized routed experts keep every normalized algorithm name.
    mixed_quant = {
        "model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"},
        "model.layers.4.mlp.experts.0.gate_proj": {"quant_algo": "fp8_pb_wo"},
    }
    _check_eq(_routed_expert_quant_algos(mixed_quant), {"NVFP4", "FP8_PB_WO"})

    # Missing, blank, None, non-string quant_algo, or non-dict routed-expert entries
    # MUST insert "" instead of being silently dropped.
    bad_entries = (
        {},
        {"quant_algo": ""},
        {"quant_algo": "   "},
        {"quant_algo": None},
        {"quant_algo": 123},
        {"quant_algo": True},
        "invalid",
        None,
        ["NVFP4"],
    )
    for bad_val in bad_entries:
        mixed_bad = {
            "model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"},
            "model.layers.78.mlp.experts.0.gate_proj": bad_val,
        }
        algos = _routed_expert_quant_algos(mixed_bad)
        _check_eq(
            algos,
            {"NVFP4", ""},
            f"expected placeholder '' preserved for {bad_val!r}",
        )

    # Bare layer expert names (e.g. Mistral Large 4 checkpoint layout before
    # module renaming): an incomplete/unquantized routed expert entry must also
    # prevent shared-expert fusion from seeing a false all-NVFP4 match.
    bare_incomplete = {
        "layers.1.experts": {"quant_algo": "NVFP4"},
        "layers.2.experts": {},
        "layers.1.shared_experts.w1": {"quant_algo": "NVFP4"},
        "layers.1.shared_experts.w2": {"quant_algo": "NVFP4"},
        "layers.1.shared_experts.w3": {"quant_algo": "NVFP4"},
    }
    bare_cfg = ModelOptMixedPrecisionConfig.from_config(
        {"quant_algo": "MIXED_PRECISION", "quantized_layers": bare_incomplete}
    )
    _check(
        bare_cfg.can_fuse_shared_expert() is False,
        "incomplete bare routed expert entry must veto shared-expert fusion",
    )

    # shared_expert-only and empty tables contain no routed experts.
    shared_only = {
        "model.layers.3.mlp.shared_experts.gate_proj": {"quant_algo": "NVFP4"},
        "model.layers.3.mlp.shared_expert_gate": {"quant_algo": "NVFP4"},
    }
    _check_eq(_routed_expert_quant_algos(shared_only), set())
    _check_eq(_routed_expert_quant_algos({}), set())


def test_has_nvfp4_routed_experts_nested_merged_cyclic_and_malformed_configs():
    has_nvfp4 = ModelOptMixedPrecisionConfig.has_nvfp4_routed_experts
    nvfp4_layers = {
        "model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"},
        "model.layers.4.mlp.experts.1.down_proj": {"quant_algo": "nvfp4"},
        "model.layers.3.mlp.shared_experts.gate_proj": {"quant_algo": "FP8"},
    }

    # 1) Flat, 1-level sidecar, 2-level, and 12-level nested "quantization" wrappers -> True
    _check(has_nvfp4({"quantized_layers": nvfp4_layers}, "modelopt_mixed") is True)
    _check(
        has_nvfp4(
            {"quantization": {"quantized_layers": nvfp4_layers}}, "modelopt_mixed"
        )
        is True
    )
    _check(
        has_nvfp4(
            {
                "quantization": {
                    "quant_algo": "MIXED_PRECISION",
                    "quantization": {"quantized_layers": nvfp4_layers},
                }
            },
            "modelopt_mixed",
        )
        is True
    )
    deep_cfg: dict = {"quantized_layers": nvfp4_layers}
    for _ in range(11):
        deep_cfg = {"quantization": deep_cfg}
    deep_cfg = {"quant_algo": "MIXED_PRECISION", "quantization": deep_cfg}
    _check(has_nvfp4(deep_cfg, "modelopt_mixed") is True)

    # 2) Merged outer + inner quantized_layers across nested "quantization":
    #    outer trunk NVFP4 + inner NextN/MTP FP8 or empty entry MUST return False.
    for inner_entry in ({"quant_algo": "FP8"}, {"quant_algo": "BF16"}, {}, None):
        merged_non_nvfp4 = {
            "quantized_layers": {
                "model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"}
            },
            "quantization": {
                "quantized_layers": {
                    "model.layers.78.mlp.experts.0.gate_proj": inner_entry
                }
            },
        }
        _check(
            has_nvfp4(merged_non_nvfp4, "modelopt_mixed") is False,
            f"outer NVFP4 + inner {inner_entry!r} must not return True",
        )

    #    Conversely, inner NVFP4 overriding an outer non-NVFP4 key on the same
    #    routed expert leaves all effective routed experts as NVFP4 -> True.
    merged_override_all_nvfp4 = {
        "quantized_layers": {
            "model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"},
            "model.layers.78.mlp.experts.0.gate_proj": {"quant_algo": "FP8"},
        },
        "quantization": {
            "quantized_layers": {
                "model.layers.78.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"}
            }
        },
    }
    _check(has_nvfp4(merged_override_all_nvfp4, "modelopt_mixed") is True)

    # 3) Cyclic self-referencing "quantization" dict terminates cleanly in O(1).
    cyclic_nvfp4: dict = {
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": nvfp4_layers,
    }
    cyclic_nvfp4["quantization"] = cyclic_nvfp4
    _check(has_nvfp4(cyclic_nvfp4, "modelopt_mixed") is True)

    cyclic_mixed: dict = {
        "quantized_layers": {
            "model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"},
            "model.layers.78.mlp.experts.0.gate_proj": {},
        }
    }
    cyclic_mixed["quantization"] = cyclic_mixed
    _check(has_nvfp4(cyclic_mixed, "modelopt_mixed") is False)

    # 4) Non-dict quant_cfg, non-dict "quantization", and non-dict "quantized_layers"
    #    must never raise AttributeError / TypeError.
    for bad_cfg in (None, [], "modelopt_mixed", 123, True):
        _check(has_nvfp4(bad_cfg, "modelopt_mixed") is False)  # type: ignore[arg-type]

    for bad_q_section in (None, "modelopt_mixed", 123, True, ["NVFP4"]):
        _check(
            has_nvfp4({"quantization": bad_q_section}, "modelopt_mixed") is False,
            f"non-dict quantization={bad_q_section!r} must return False",
        )
        _check(
            has_nvfp4(
                {
                    "quantized_layers": nvfp4_layers,
                    "quantization": bad_q_section,
                },
                "modelopt_mixed",
            )
            is True
        )

    _check(
        has_nvfp4(
            {
                "quantized_layers": ["not_a_dict"],
                "quantization": {"quantized_layers": nvfp4_layers},
            },
            "modelopt_mixed",
        )
        is True
    )
    _check(has_nvfp4({"quantized_layers": ["not_a_dict"]}, "modelopt_mixed") is False)

    # 5) False-positive guards: non-modelopt_mixed, empty, or shared_expert-only.
    for other_quant in (None, "", "fp8", "modelopt_fp8", "modelopt_fp4", "mxfp4"):
        _check(has_nvfp4({"quantized_layers": nvfp4_layers}, other_quant) is False)
    _check(has_nvfp4({"quantized_layers": {}}, "modelopt_mixed") is False)
    _check(
        has_nvfp4(
            {
                "quantized_layers": {
                    "model.layers.3.mlp.shared_experts.gate_proj": {
                        "quant_algo": "NVFP4"
                    }
                }
            },
            "modelopt_mixed",
        )
        is False
    )


def test_quant_utils_has_modelopt_mixed_nvfp4_experts_caller_parity():
    mistral_hf = NS(
        architectures=["MistralLarge4ForCausalLM"],
        model_type="mistral_large_4",
    )
    other_hf = NS(
        architectures=["GlmMoeDsaForCausalLM"],
        model_type="glm_moe_dsa",
    )
    all_nvfp4_nested = {
        "quantization": {
            "quantization": {
                "quantized_layers": {
                    "layers.1.experts": {"quant_algo": "NVFP4"},
                    "layers.1.shared_experts.w1": {"quant_algo": "FP8_PB_WO"},
                }
            }
        }
    }
    partial_unquant = {
        "quantization": {
            "quantized_layers": {
                "layers.1.experts": {"quant_algo": "NVFP4"},
                "layers.2.experts": {},
            }
        }
    }

    with override_platform(is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False):
        _check(
            has_modelopt_mixed_nvfp4_experts(
                hf_config=mistral_hf,
                hf_quant_config=all_nvfp4_nested,
                quantization="modelopt_mixed",
            )
            is True
        )
        _check(
            has_modelopt_mixed_nvfp4_experts(
                hf_config=mistral_hf,
                hf_quant_config=partial_unquant,
                quantization="modelopt_mixed",
            )
            is False
        )
        _check(
            has_modelopt_mixed_nvfp4_experts(
                hf_config=mistral_hf,
                hf_quant_config=None,  # type: ignore[arg-type]
                quantization="modelopt_mixed",
            )
            is False
        )
        _check(
            has_modelopt_mixed_nvfp4_experts(
                hf_config=other_hf,
                hf_quant_config=all_nvfp4_nested,
                quantization="modelopt_mixed",
            )
            is False
        )
        _check(
            has_modelopt_mixed_nvfp4_experts(
                hf_config=mistral_hf,
                hf_quant_config=all_nvfp4_nested,
                quantization="fp8",
            )
            is False
        )

    # Non-SM100 platform must return False even when every routed expert is NVFP4.
    with override_platform(is_cuda=True, is_sm90=True, is_sm100=False, is_hip=False):
        _check(
            has_modelopt_mixed_nvfp4_experts(
                hf_config=mistral_hf,
                hf_quant_config=all_nvfp4_nested,
                quantization="modelopt_mixed",
            )
            is False
        )


def test_weight_utils_get_quant_config_and_from_config_routing_parity(tmp_path):
    p = "model.language_model.layers"
    fake_moe = object.__new__(FusedMoE)
    load_cfg = NS(
        download_dir=None,
        model_loader_extra_config={},
        load_format=LoadFormat.DUMMY,
    )

    def _load_runtime_quant_cfg(inline_qcfg, model_dir):
        hf_dict = {
            "architectures": ["GlmMoeDsaForCausalLM"],
            "quantization_config": inline_qcfg,
        }
        mc = NS(
            quantization="modelopt_mixed",
            hf_config=hf_dict,
            model_path=str(model_dir),
            revision=None,
            is_draft_model=False,
            is_draft_quantization_explicit=False,
        )
        return _get_quant_config(mc, load_cfg, {})

    # (a) Complete inline config.json (has top-level quantized_layers + kv_cache_*)
    #     takes precedence over a stale hf_quant_config.json sidecar in _get_quant_config.
    dir_inline = tmp_path / "ckpt_inline_wins"
    dir_inline.mkdir()
    inline_complete = {
        "quant_method": "modelopt_mixed",
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_quant_algo": "FP8",
        "quantized_layers": {
            f"{p}.10.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"},
        },
    }
    stale_sidecar = {
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": "FP8",
            "quantized_layers": {
                f"{p}.10.mlp.experts.0.gate_proj": {"quant_algo": "FP8"},
                f"{p}.78.mlp.experts.0.gate_proj": {"quant_algo": "FP8"},
            },
        }
    }
    (dir_inline / "hf_quant_config.json").write_text(
        json.dumps(stale_sidecar), encoding="utf-8"
    )
    rt_inline = _load_runtime_quant_cfg(inline_complete, dir_inline)
    _check(isinstance(rt_inline, ModelOptMixedPrecisionConfig))
    _check_eq(rt_inline.resolve_quant_algo(f"{p}.10.mlp.experts"), "NVFP4")
    _check(rt_inline.get_quant_method(fake_moe, f"{p}.78.mlp.experts") is None)
    _check(
        ModelOptMixedPrecisionConfig.has_nvfp4_routed_experts(
            inline_complete, "modelopt_mixed"
        )
        is True
    )

    # (b) Nested or incomplete inline config.json falls through to hf_quant_config.json
    #     sidecar in _get_quant_config; when sidecar leaves NextN (layer 78) with an
    #     empty/BF16 recipe, runtime get_quant_method returns None (unquantized) AND
    #     has_nvfp4_routed_experts(sidecar, "modelopt_mixed") agrees (False).
    dir_sidecar = tmp_path / "ckpt_sidecar_wins"
    dir_sidecar.mkdir()
    nested_inline = {
        "quant_method": "modelopt_mixed",
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": "FP8",
            "quantized_layers": {
                f"{p}.10.mlp.experts.0.gate_proj": {"quant_algo": "FP8"},
            },
        },
    }
    sidecar_with_unquant_nextn = {
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": "FP8",
            "quantized_layers": {
                f"{p}.10.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"},
                f"{p}.78.mlp.experts": {"quant_algo": ""},
                f"{p}.78.mlp.shared_experts.gate_proj": {"quant_algo": "NVFP4"},
            },
        }
    }
    (dir_sidecar / "hf_quant_config.json").write_text(
        json.dumps(sidecar_with_unquant_nextn), encoding="utf-8"
    )
    rt_sidecar = _load_runtime_quant_cfg(nested_inline, dir_sidecar)
    _check(isinstance(rt_sidecar, ModelOptMixedPrecisionConfig))
    _check_eq(rt_sidecar.resolve_quant_algo(f"{p}.10.mlp.experts"), "NVFP4")
    _check_eq(rt_sidecar.resolve_quant_algo(f"{p}.78.mlp.experts"), "")
    _check(rt_sidecar.get_quant_method(fake_moe, f"{p}.78.mlp.experts") is None)
    _check_eq(
        ModelOptMixedPrecisionConfig.has_nvfp4_routed_experts(
            sidecar_with_unquant_nextn, "modelopt_mixed"
        ),
        all(
            rt_sidecar.resolve_quant_algo(layer) == "NVFP4"
            for layer in (f"{p}.10.mlp.experts", f"{p}.78.mlp.experts")
        ),
    )
    _check(
        ModelOptMixedPrecisionConfig.has_nvfp4_routed_experts(
            sidecar_with_unquant_nextn, "modelopt_mixed"
        )
        is False
    )

    # (c) Exact fused-layer precedence over child shard prefix + WeightsMapper
    #     remapping for NextN decoder prefix and language_model. stripping.
    conflict_parent_bf16 = ModelOptMixedPrecisionConfig.from_config(
        {
            "quant_algo": "MIXED_PRECISION",
            "ignore": [
                "model.language_model.layers.78.mlp.experts",
                "language_model.lm_head",
            ],
            "quantized_layers": {
                "model.language_model.layers.10.mlp.experts.0.gate_proj": {
                    "quant_algo": "NVFP4"
                },
                "model.language_model.layers.78.mlp.experts": {"quant_algo": "BF16"},
                "model.language_model.layers.78.mlp.experts.0.gate_proj": {
                    "quant_algo": "NVFP4"
                },
            },
        }
    )
    _check_eq(
        conflict_parent_bf16.resolve_quant_algo("model.layers.78.mlp.experts"),
        "BF16",
        "exact fused-layer key must take precedence over child shard keys",
    )
    _check(
        conflict_parent_bf16.get_quant_method(fake_moe, "model.layers.78.mlp.experts")
        is None
    )

    mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.language_model.layers.78.": "model.decoder.",
            "model.language_model.": "model.",
        }
    )
    conflict_parent_bf16.apply_weight_name_mapper(mapper)
    _check(conflict_parent_bf16.is_layer_excluded("model.decoder.mlp.experts") is True)
    _check(conflict_parent_bf16.is_layer_excluded("lm_head") is True)
    _check_eq(
        conflict_parent_bf16.resolve_quant_algo("model.decoder.mlp.experts"), "BF16"
    )
    _check_eq(
        conflict_parent_bf16.resolve_quant_algo("model.layers.10.mlp.experts"),
        "NVFP4",
    )


def test_build_mega_moe_weights_sets_no_fallback_and_apply_rejects_fallback(
    monkeypatch,
):
    fake_dg = types.ModuleType("deep_gemm")
    fake_dg_utils = types.ModuleType("deep_gemm.utils")
    fake_dg_math = types.ModuleType("deep_gemm.utils.math")
    fake_dg_math.transform_ue4m3_sf_into_required_layout = lambda sf, n: sf
    fake_dg.transform_weights_for_mega_moe = lambda w13, w2, mma_type: (w13, w2)
    monkeypatch.setitem(sys.modules, "deep_gemm", fake_dg)
    monkeypatch.setitem(sys.modules, "deep_gemm.utils", fake_dg_utils)
    monkeypatch.setitem(sys.modules, "deep_gemm.utils.math", fake_dg_math)
    monkeypatch.setattr(mega_moe, "check_mega_moe_shapes", lambda **kwargs: None)

    layer = torch.nn.Module()
    layer.moe_runner_config = NS(is_gated=True)
    layer.num_local_experts = 2
    layer.num_experts = 2
    layer.moe_ep_rank = 0
    layer.register_parameter(
        "w13_weight",
        torch.nn.Parameter(
            torch.zeros((2, 16, 16), dtype=torch.uint8), requires_grad=False
        ),
    )
    layer.register_parameter(
        "w13_weight_scale",
        torch.nn.Parameter(
            torch.zeros((2, 16, 2), dtype=torch.uint8), requires_grad=False
        ),
    )
    layer.register_parameter(
        "w13_weight_scale_2",
        torch.nn.Parameter(
            torch.ones((2, 2), dtype=torch.float32), requires_grad=False
        ),
    )
    layer.register_parameter(
        "w2_weight",
        torch.nn.Parameter(
            torch.zeros((2, 32, 4), dtype=torch.uint8), requires_grad=False
        ),
    )
    layer.register_parameter(
        "w2_weight_scale",
        torch.nn.Parameter(
            torch.zeros((2, 32, 1), dtype=torch.uint8), requires_grad=False
        ),
    )
    layer.register_parameter(
        "w2_weight_scale_2",
        torch.nn.Parameter(
            torch.ones((2,), dtype=torch.float32), requires_grad=False
        ),
    )
    layer.register_parameter(
        "w2_input_scale",
        torch.nn.Parameter(
            torch.ones((2,), dtype=torch.float32), requires_grad=False
        ),
    )

    method = object.__new__(ModelOptNvFp4FusedMoEMethod)
    method.use_flashinfer_trtllm_weight_layout = False
    method._build_mega_moe_weights(layer)

    _check(
        getattr(layer, "_mega_moe_nvfp4", False) is True,
        "_mega_moe_nvfp4 must be True",
    )
    _check(
        getattr(layer, "_mega_moe_no_fallback", False) is True,
        "_mega_moe_no_fallback must be True",
    )
    _check(
        getattr(layer, "_mega_moe_weights_built", False) is True,
        "_mega_moe_weights_built must be True",
    )

    # Confirm repacked NVFP4 MegaMoE experts reject standard fused-MoE fallback.
    with pytest.raises(
        RuntimeError,
        match="NVFP4 MegaMoE experts cannot fall back to the fused MoE path",
    ):
        method.apply(layer, dispatch_output=None)  # type: ignore[arg-type]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
