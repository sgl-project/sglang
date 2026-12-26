"""Unit tests for MegaMoE startup token-budget detection and sizing alignment.

Covers:
1. Hook vs Runtime Parity:
   - ``_raw_quant_config`` vs ``weight_utils._get_quant_config`` inline/sidecar
     source selection;
   - ``mega_moe_needs_token_budget`` vs ``ModelOptMixedPrecisionConfig`` routed
     expert dispatch on SM100 (``NVFP4``, ``FP8_PB_WO``, ``FP8_BLOCK_SCALES``,
     ``MXFP8``, plain ``FP8``);
   - ``_auto_max_running_requests_per_worker`` vs
     ``KVCacheConfigurator.resolve_max_num_reqs`` and
     ``kv.sizing._request_estimate``.
2. SM100 ``modelopt_mixed`` routed-expert detection across flat, nested,
   deeply nested, cyclic, and ``hf_quant_config.json`` sidecar layouts.
3. Four-category False-Positive Matrix:
   - omitted ``--max-running-requests`` non-speculative & small-pool deployments;
   - ``TP8 + DP4`` (``attn_tp_size = 2``) decode and prefill token sharding;
   - ``PP > 1 + enable_dynamic_chunking`` honoring ``max_prefill_buffer_tokens``;
   - prefill CP inactive / interleave / zigzag bounds & two-stage
     ``run_resolution_pipeline`` end-to-end validation.
"""

from __future__ import annotations

import inspect
import json
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from sglang.srt.arg_groups import mega_moe_hook as hook
from sglang.srt.arg_groups import pipeline
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.arg_groups.parallel_hook import handle_data_parallelism
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.modelopt_quant import ModelOptMixedPrecisionConfig
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    Phase,
    PhaseConfig,
    with_phase,
)
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Architecture with runtime non-mega fallback unless routed experts are
# repacked into a no-fallback MegaMoE layout (NVFP4 or SM100 block-FP8/MXFP8).
_FALLBACK_MOE_ARCH = "DeepseekV3ForCausalLM"


def _check(cond: bool, msg: str = "") -> None:
    """Assertion helper that stays active under ``python -O``."""
    if not cond:
        raise AssertionError(msg)


def _check_eq(actual, expected, msg: str = "") -> None:
    if actual != expected:
        prefix = f"{msg}: " if msg else ""
        raise AssertionError(f"{prefix}expected {expected!r}, got {actual!r}")


def _moe_hf_config(qcfg=None, arch: str = _FALLBACK_MOE_ARCH):
    return NS(
        architectures=[arch],
        model_type="deepseek_v3",
        num_hidden_layers=61,
        quantization_config=qcfg,
    )


def _budget_view(
    *,
    tp_size=8,
    attn_dp_size=8,
    attn_cp_size=1,
    ep_size=8,
    pp_size=1,
    max_running_requests=512,
    decode_max_bs=32,
    decode_bs=None,
    decode_backend=Backend.FULL,
    prefill_max_bs=None,
    prefill_bs=None,
    prefill_backend=Backend.DISABLED,
    chunked_prefill_size=2048,
    max_prefill_tokens=2048,
    enable_prefill_cp=False,
    enable_dynamic_chunking=False,
    disaggregation_mode="decode",
    moe_a2a_backend="megamoe",
    speculative_algorithm="EAGLE",
    speculative_num_draft_tokens=6,
    speculative_eagle_topk=1,
    speculative_moe_a2a_backend="none",
    quantization="modelopt_mixed",
    model_path="/tmp/nonexistent_moe_model",
    encoder_only=False,
):
    cg = CudaGraphConfig(
        decode=PhaseConfig(
            backend=decode_backend, max_bs=decode_max_bs, bs=decode_bs
        ),
        prefill=PhaseConfig(
            backend=prefill_backend, max_bs=prefill_max_bs, bs=prefill_bs
        ),
    )
    return NS(
        dp_size=1,
        tp_size=tp_size,
        attn_dp_size=attn_dp_size,
        attn_cp_size=attn_cp_size,
        ep_size=ep_size,
        moe_dp_size=1,
        dcp_size=1,
        pp_size=pp_size,
        max_running_requests=max_running_requests,
        cuda_graph_config=cg,
        chunked_prefill_size=chunked_prefill_size,
        max_prefill_tokens=max_prefill_tokens,
        enable_prefill_cp=enable_prefill_cp,
        enable_dynamic_chunking=enable_dynamic_chunking,
        disaggregation_mode=disaggregation_mode,
        moe_a2a_backend=moe_a2a_backend,
        speculative_algorithm=speculative_algorithm,
        speculative_num_draft_tokens=speculative_num_draft_tokens,
        speculative_eagle_topk=speculative_eagle_topk,
        speculative_moe_a2a_backend=speculative_moe_a2a_backend,
        quantization=quantization,
        model_path=model_path,
        encoder_only=encoder_only,
        ep_join_mode=None,
        ep_join_rank_offset=0,
        revision=None,
    )


# ---------------------------------------------------------------------------
# 1. SM100 modelopt_mixed routed-expert detection & adversarial config hygiene
# ---------------------------------------------------------------------------


def test_mega_moe_needs_token_budget_modelopt_mixed_matrix(tmp_path):
    arch = _FALLBACK_MOE_ARCH
    with override_platform(is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False):
        # Plain unquantized arch not in MEGA_MOE_NO_FALLBACK_ARCHS -> False
        _check(not hook.mega_moe_needs_token_budget(arch, {}, None))

        # Flat modelopt_mixed with NVFP4 routed expert -> True
        flat = {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"}
            },
        }
        _check(hook.mega_moe_needs_token_budget(arch, flat, "modelopt_mixed"))
        _check(hook.mega_moe_needs_token_budget(arch, flat, None))

        # Nested hf_quant_config.json format -> True
        nested = {"quantization": flat}
        _check(hook.mega_moe_needs_token_budget(arch, nested, "modelopt_mixed"))
        _check(hook.mega_moe_needs_token_budget(arch, nested, None))

        # Conservative safety: missing, empty, shared_expert-only, or malformed -> True
        for qcfg in (
            {},
            {"quant_algo": "MIXED_PRECISION"},
            {"quant_algo": "MIXED_PRECISION", "quantized_layers": {}},
            {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.layers.3.mlp.shared_experts.gate_proj": {"quant_algo": "FP8"}
                },
            },
            {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "FP8"},
                    "model.layers.4.mlp.experts.0.gate_proj": {},
                },
            },
            {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "FP8"},
                    "model.layers.4.mlp.experts.0.gate_proj": {"quant_algo": "   "},
                },
            },
            {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "FP8"},
                    "model.layers.4.mlp.experts.0.gate_proj": {"quant_algo": 123},
                },
            },
            {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "FP8"},
                    "model.layers.4.mlp.experts.0.gate_proj": {
                        "quant_algo": "UNKNOWN_CUSTOM_ALGO"
                    },
                },
            },
        ):
            _check(
                hook.mega_moe_needs_token_budget(arch, qcfg, "modelopt_mixed"),
                f"expected conservative True for {qcfg!r}",
            )

        # Confirmed all-FP8 (per-tensor FP8) routed experts -> False
        all_fp8 = {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "FP8"},
                "model.layers.4.mlp.experts.0.gate_proj": {"quant_algo": "FP8"},
            },
        }
        _check(not hook.mega_moe_needs_token_budget(arch, all_fp8, "modelopt_mixed"))

        # Sidecar hf_quant_config.json is expanded by validate_mega_moe_token_budget_for_model
        (tmp_path / "hf_quant_config.json").write_text(
            json.dumps(nested), encoding="utf-8"
        )
        v = _budget_view(
            model_path=str(tmp_path),
            quantization=None,
            max_running_requests=512,
            attn_dp_size=8,
            tp_size=8,
            decode_max_bs=32,
            speculative_algorithm="EAGLE",
            speculative_num_draft_tokens=6,
            speculative_eagle_topk=1,
            disaggregation_mode="decode",
        )
        mc = NS(
            hf_config=_moe_hf_config(qcfg=None),
            hf_quant_config={},
            is_fp4_experts=False,
            quantization=None,
        )
        with (
            patch.object(hook, "resolving_view", return_value=v),
            patch.object(hook, "model_config_of", return_value=mc),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(256),
        ):
            with pytest.raises(ValueError, match="384"):
                hook.validate_mega_moe_token_budget_for_model(v)


def test_corrupted_sidecar_deep_nesting_cyclic_and_weight_block_size_hygiene(tmp_path):
    arch = _FALLBACK_MOE_ARCH
    qf = tmp_path / "hf_quant_config.json"
    inline_mixed = {"quant_method": "modelopt_mixed", "ignore": ["lm_head"]}

    # 1) Corrupted / empty / non-dict sidecars do not crash and keep conservative guard
    for payload in ('{"quantization": ', "", "null", "[1, 2, 3]", "123"):
        qf.write_text(payload, encoding="utf-8")
        v = _budget_view(
            model_path=str(tmp_path),
            quantization="modelopt_mixed",
            max_running_requests=512,
            attn_dp_size=8,
            tp_size=8,
            decode_max_bs=32,
            speculative_algorithm="EAGLE",
            speculative_num_draft_tokens=6,
            speculative_eagle_topk=1,
            disaggregation_mode="decode",
        )
        mc = NS(
            hf_config=_moe_hf_config(qcfg=inline_mixed),
            hf_quant_config={},
            is_fp4_experts=False,
            quantization="modelopt_mixed",
        )
        with (
            override_platform(is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False),
            patch.object(hook, "resolving_view", return_value=v),
            patch.object(hook, "model_config_of", return_value=mc),
        ):
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(384):
                hook.validate_mega_moe_token_budget_for_model(v)
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(256):
                with pytest.raises(ValueError, match="384"):
                    hook.validate_mega_moe_token_budget_for_model(v)

    # 2) Double-nested, 12-level nested, cyclic dict, and quantization=None preserve metadata
    nvfp4_ql = {"model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"}}
    deep: dict = {"quantized_layers": nvfp4_ql}
    for _ in range(11):
        deep = {"quantization": deep}
    deep = {"quant_algo": "MIXED_PRECISION", "quantization": deep}

    cyclic: dict = {"quant_algo": "MIXED_PRECISION", "quantized_layers": nvfp4_ql}
    cyclic["quantization"] = cyclic

    with override_platform(is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False):
        for qcfg in (
            {
                "quantization": {
                    "quant_algo": "MIXED_PRECISION",
                    "quantization": {"quantized_layers": nvfp4_ql},
                }
            },
            {
                "quantization": {
                    "quant_method": "modelopt_mixed",
                    "quantization": {"quantized_layers": nvfp4_ql},
                }
            },
            {"quant_method": "modelopt_mixed", "quantization": None},
            {"quant_algo": "NVFP4", "quantization": None},
            deep,
            cyclic,
        ):
            _check(
                hook.mega_moe_needs_token_budget(arch, qcfg, None) is True,
                f"expected True for {qcfg!r}",
            )

        # 3) Non-iterable weight_block_size does not raise TypeError
        for bad_wbs in (128, True, "128", {"block": 128}):
            _check(
                hook.mega_moe_needs_token_budget(
                    arch, {"weight_block_size": bad_wbs}, None
                )
                is False,
                f"scalar weight_block_size={bad_wbs!r} must not raise TypeError",
            )
        _check(
            hook.mega_moe_needs_token_budget(
                arch, {"weight_block_size": [128, 128]}, None
            )
            is True
        )
        _check(
            hook.mega_moe_needs_token_budget(
                arch, {"weight_block_size": (128, 128)}, None
            )
            is True
        )


# ---------------------------------------------------------------------------
# 2. Hook vs Runtime Parity (weight_utils, ModelOptMixedPrecisionConfig, KVCacheConfigurator)
# ---------------------------------------------------------------------------


def test_hook_vs_weight_utils_quant_config_source_selection_parity(tmp_path):
    """Hook _raw_quant_config must select the exact same inline vs
    hf_quant_config.json sidecar source as weight_utils._get_quant_config."""
    from sglang.srt.model_loader.weight_utils import _get_quant_config

    layer_key = "model.layers.10.mlp.experts"
    load_cfg = NS(download_dir=None, model_loader_extra_config={})

    # Case A: Nested inline modelopt_mixed lacks top-level quantized_layers/kv_cache_*
    # so weight_utils._get_quant_config falls through to hf_quant_config.json sidecar.
    dir_a = tmp_path / "case_nested_inline"
    dir_a.mkdir()
    nested_inline = {
        "quant_method": "modelopt_mixed",
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": "FP8",
            "quantized_layers": {
                f"{layer_key}.0.gate_proj": {"quant_algo": "FP8"},
            },
        },
    }
    sidecar_nvfp4 = {
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": "FP8",
            "quantized_layers": {
                f"{layer_key}.0.gate_proj": {"quant_algo": "NVFP4"},
            },
        }
    }
    (dir_a / "hf_quant_config.json").write_text(
        json.dumps(sidecar_nvfp4), encoding="utf-8"
    )

    # Case B: Incomplete top-level inline (missing kv_cache_quant_algo / kv_cache_scheme)
    # also falls through to hf_quant_config.json sidecar.
    dir_b = tmp_path / "case_incomplete_inline"
    dir_b.mkdir()
    incomplete_inline = {
        "quant_method": "modelopt_mixed",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {
            f"{layer_key}.0.gate_proj": {"quant_algo": "FP8"},
        },
    }
    (dir_b / "hf_quant_config.json").write_text(
        json.dumps(sidecar_nvfp4), encoding="utf-8"
    )

    # Case C: Complete top-level inline (has quantized_layers + kv_cache_quant_algo
    # or kv_cache_scheme) wins and ignores a stale local hf_quant_config.json sidecar.
    dir_c1 = tmp_path / "case_complete_kv_algo"
    dir_c1.mkdir()
    complete_inline_algo = {
        "quant_method": "modelopt_mixed",
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_quant_algo": "FP8",
        "quantized_layers": {
            f"{layer_key}.0.gate_proj": {"quant_algo": "NVFP4"},
        },
    }
    stale_sidecar_fp8 = {
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": "FP8",
            "quantized_layers": {
                f"{layer_key}.0.gate_proj": {"quant_algo": "FP8"},
            },
        }
    }
    (dir_c1 / "hf_quant_config.json").write_text(
        json.dumps(stale_sidecar_fp8), encoding="utf-8"
    )

    dir_c2 = tmp_path / "case_complete_kv_scheme"
    dir_c2.mkdir()
    complete_inline_scheme = {
        "quant_method": "modelopt_mixed",
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_scheme": {"type": "float", "num_bits": 8},
        "quantized_layers": {
            f"{layer_key}.0.gate_proj": {"quant_algo": "NVFP4"},
        },
    }
    (dir_c2 / "hf_quant_config.json").write_text(
        json.dumps(stale_sidecar_fp8), encoding="utf-8"
    )

    with override_platform(is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False):
        for label, ckpt_dir, inline_cfg in (
            ("nested_inline_uses_sidecar", dir_a, nested_inline),
            ("incomplete_inline_uses_sidecar", dir_b, incomplete_inline),
            ("complete_kv_algo_ignores_stale_sidecar", dir_c1, complete_inline_algo),
            (
                "complete_kv_scheme_ignores_stale_sidecar",
                dir_c2,
                complete_inline_scheme,
            ),
        ):
            loader_mc = NS(
                quantization="modelopt_mixed",
                hf_config={
                    "architectures": [_FALLBACK_MOE_ARCH],
                    "quantization_config": dict(inline_cfg),
                },
                model_path=str(ckpt_dir),
                revision=None,
                is_draft_model=False,
            )
            rt_quant_cfg = _get_quant_config(loader_mc, load_cfg, {})
            _check(isinstance(rt_quant_cfg, ModelOptMixedPrecisionConfig), label)
            rt_algo = rt_quant_cfg.resolve_quant_algo(layer_key)
            _check_eq(rt_algo, "NVFP4", f"{label}: runtime loader must resolve NVFP4")

            v = _budget_view(
                model_path=str(ckpt_dir),
                quantization="modelopt_mixed",
                max_running_requests=512,
                attn_dp_size=8,
                tp_size=8,
                decode_max_bs=32,
                speculative_algorithm="EAGLE",
                speculative_num_draft_tokens=6,
                speculative_eagle_topk=1,
                disaggregation_mode="decode",
            )
            mc = NS(
                hf_config=_moe_hf_config(qcfg=dict(inline_cfg)),
                hf_quant_config={},
                is_fp4_experts=False,
                quantization="modelopt_mixed",
            )
            with (
                patch.object(hook, "resolving_view", return_value=v),
                patch.object(hook, "model_config_of", return_value=mc),
                envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(256),
            ):
                with pytest.raises(ValueError, match="384"):
                    hook.validate_mega_moe_token_budget_for_model(v)


def test_sm100_modelopt_mixed_routed_experts_hook_vs_runtime_dispatch_parity(tmp_path):
    """SM100 modelopt_mixed with NVFP4, FP8_PB_WO, FP8_BLOCK_SCALES, or MXFP8
    routed experts (without top-level weight_block_size, both inline and via
    hf_quant_config.json sidecar) must match ModelOptMixedPrecisionConfig
    runtime MoE dispatch."""
    from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
    from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod
    from sglang.srt.layers.quantization.modelopt_quant import (
        ModelOptNvFp4FusedMoEMethod,
    )

    arch = _FALLBACK_MOE_ARCH
    fake_moe = object.__new__(FusedMoE)

    with override_platform(
        is_cuda=True, is_sm90=False, is_sm100=True, is_blackwell=True, is_hip=False
    ):
        for algo in ("NVFP4", "FP8_PB_WO", "FP8_BLOCK_SCALES", "MXFP8"):
            qcfg = {
                "quant_method": "modelopt_mixed",
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": "FP8",
                "quantized_layers": {
                    "model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": algo},
                    "model.layers.3.mlp.shared_experts.gate_proj": {
                        "quant_algo": "FP8"
                    },
                },
            }
            rt_cfg = ModelOptMixedPrecisionConfig.from_config(qcfg)
            rt_method = rt_cfg.get_quant_method(fake_moe, "model.layers.3.mlp.experts")
            rt_needs_sm100_budget = isinstance(
                rt_method, ModelOptNvFp4FusedMoEMethod
            ) or (
                isinstance(rt_method, Fp8MoEMethod)
                and (
                    rt_method.use_mxfp8
                    or list(rt_method.quant_config.weight_block_size or [])
                    == [128, 128]
                )
            )
            _check(rt_needs_sm100_budget is True, f"runtime dispatch for {algo}")

            # Flat, nested, and sidecar layouts all agree with runtime
            for variant in (qcfg, {"quantization": qcfg}):
                hook_needs = hook.mega_moe_needs_token_budget(
                    arch, variant, "modelopt_mixed"
                )
                _check_eq(
                    hook_needs,
                    rt_needs_sm100_budget,
                    f"hook/runtime mismatch for {algo}",
                )

            sidecar_dir = tmp_path / f"sidecar_{algo.lower()}"
            sidecar_dir.mkdir()
            (sidecar_dir / "hf_quant_config.json").write_text(
                json.dumps({"quantization": qcfg}), encoding="utf-8"
            )
            v = _budget_view(
                model_path=str(sidecar_dir),
                quantization=None,
                max_running_requests=512,
                attn_dp_size=8,
                tp_size=8,
                decode_max_bs=32,
                speculative_algorithm="EAGLE",
                speculative_num_draft_tokens=6,
                speculative_eagle_topk=1,
                disaggregation_mode="decode",
            )
            mc = NS(
                hf_config=_moe_hf_config(qcfg=None),
                hf_quant_config={},
                is_fp4_experts=False,
                quantization="modelopt_mixed",
            )
            with (
                patch.object(hook, "resolving_view", return_value=v),
                patch.object(hook, "model_config_of", return_value=mc),
                envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(256),
            ):
                with pytest.raises(ValueError, match="384"):
                    hook.validate_mega_moe_token_budget_for_model(v)

        # Shared-expert-only FP8_PB_WO with plain per-tensor FP8 routed experts -> False
        shared_only_pb = {
            "quant_method": "modelopt_mixed",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": "FP8",
            "quantized_layers": {
                "model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "FP8"},
                "model.layers.3.mlp.shared_experts.gate_proj": {
                    "quant_algo": "FP8_PB_WO"
                },
            },
        }
        rt_cfg_plain = ModelOptMixedPrecisionConfig.from_config(shared_only_pb)
        rt_method_plain = rt_cfg_plain.get_quant_method(
            fake_moe, "model.layers.3.mlp.experts"
        )
        _check(
            not isinstance(rt_method_plain, (Fp8MoEMethod, ModelOptNvFp4FusedMoEMethod))
        )
        _check(
            hook.mega_moe_needs_token_budget(arch, shared_only_pb, "modelopt_mixed")
            is False
        )

    # On SM90 (not SM100), modelopt_mixed FP8_PB_WO / MXFP8 does not trigger SM100 gate
    with override_platform(is_cuda=True, is_sm90=True, is_sm100=False, is_hip=False):
        qcfg_pb = {
            "quant_method": "modelopt_mixed",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": "FP8",
            "quantized_layers": {
                "model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "FP8_PB_WO"},
            },
        }
        _check(
            hook.mega_moe_needs_token_budget(arch, qcfg_pb, "modelopt_mixed") is False
        )


def test_auto_max_running_requests_hook_vs_runtime_kv_configurator_parity():
    """Feed identical boundary inputs to _auto_max_running_requests_per_worker,
    KVCacheConfigurator.resolve_max_num_reqs, and kv.sizing._request_estimate."""
    import sglang.srt.mem_cache.kv_cache_configurator as kvc_mod
    from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, _request_estimate
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

    cases = (
        # (max_total_tokens, context_len, auto_kv_active, disagg_mode, decode_max_bs, expected)
        (131072, 262144, False, "decode", 64, 2048),
        (2048, 262144, False, "decode", 64, 1024),
        (524288, 89600, False, "decode", 64, 2995),
        (1048576, 65536, False, "decode", 64, 4096),
        (131072, 262144, True, "decode", 256, 256),
        (131072, 262144, True, "prefill", 256, 2048),
    )

    for (
        max_total_tokens,
        context_len,
        auto_kv_active,
        disagg_mode,
        decode_max_bs,
        expected,
    ) in cases:
        v = _budget_view(
            tp_size=8,
            attn_dp_size=8,
            max_running_requests=None,
            decode_max_bs=decode_max_bs,
            decode_backend=Backend.FULL,
            disaggregation_mode=disagg_mode,
            speculative_algorithm=None,
            speculative_num_draft_tokens=None,
            speculative_eagle_topk=None,
        )
        v.max_total_tokens = max_total_tokens
        v.context_length = context_len
        v._auto_kv_sizing_decision = NS(active=auto_kv_active)

        # 1) Real KVCacheConfigurator.resolve_max_num_reqs
        fake_kvc = NS(
            _unified_sized=None,
            model_config=NS(context_len=context_len),
            attn_dp_size=8,
            post_capture_kv_active=auto_kv_active,
            mambaish_config=None,
        )
        fake_kvc._post_capture_decode_graph_max_bs = (
            KVCacheConfigurator._post_capture_decode_graph_max_bs.__get__(
                fake_kvc, KVCacheConfigurator
            )
        )
        with (
            patch.object(
                kvc_mod, "get_memory", return_value=NS(enable_unified_memory=False)
            ),
            patch.object(
                kvc_mod, "get_schedule", return_value=NS(max_running_requests=None)
            ),
            patch.object(
                kvc_mod,
                "get_disagg",
                return_value=NS(disaggregation_mode=disagg_mode),
            ),
            patch.object(
                kvc_mod,
                "get_exec",
                return_value=NS(graph=NS(cuda_graph_config=v.cuda_graph_config)),
            ),
        ):
            rt_reqs = KVCacheConfigurator.resolve_max_num_reqs(
                fake_kvc, max_total_tokens
            )

        _check_eq(rt_reqs, expected, f"runtime resolve_max_num_reqs for {cases}")

        # 2) Unified memory kv.sizing._request_estimate (when post-capture clamp inactive)
        if not auto_kv_active:
            sizing_reqs = _request_estimate(
                None,
                KVSizingInputs(
                    full_tokens=max_total_tokens,
                    context_len=context_len,
                    req_to_token_row_width=context_len,
                ),
            )
            _check_eq(sizing_reqs, rt_reqs, "kv.sizing._request_estimate parity")

        # 3) Startup hook validation parity via validate_mega_moe_token_budget
        with (
            override_platform(is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False),
            patch.object(hook, "resolving_view", return_value=v),
        ):
            if hasattr(hook, "_auto_max_running_requests_per_worker"):
                hook_reqs = hook._auto_max_running_requests_per_worker(v, v)
                _check_eq(
                    hook_reqs,
                    rt_reqs,
                    f"hook vs runtime mismatch for tokens={max_total_tokens}, ctx={context_len}",
                )
            if disagg_mode == "decode":
                with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                    rt_reqs
                ):
                    hook.validate_mega_moe_token_budget(v, _FALLBACK_MOE_ARCH)
                with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                    rt_reqs - 1
                ):
                    with pytest.raises(ValueError, match=str(rt_reqs)):
                        hook.validate_mega_moe_token_budget(v, _FALLBACK_MOE_ARCH)


# ---------------------------------------------------------------------------
# 3. Four-Category False-Positive Matrix & Speculative / Pipeline Coverage
# ---------------------------------------------------------------------------


def test_fp_matrix_cat1_omitted_max_running_requests_small_pool_no_4096_false_reject():
    """False-Positive Matrix ①: Omitted --max-running-requests on a 131K token
    pool / 262K context resolves to 2048 requests per worker; cap=2048 must
    pass without a hardcoded 4096 false rejection, while real overflows fail."""
    with override_platform(is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False):
        # 1) 131K pool / 262K ctx, non-speculative -> 2048 requests/rank
        v_131k = _budget_view(
            tp_size=8,
            attn_dp_size=8,
            max_running_requests=None,
            decode_max_bs=64,
            speculative_algorithm=None,
            speculative_num_draft_tokens=None,
            speculative_eagle_topk=None,
            disaggregation_mode="decode",
        )
        v_131k.max_total_tokens = 131072
        v_131k.context_length = 262144

        with patch.object(hook, "resolving_view", return_value=v_131k):
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                2048
            ):
                hook.validate_mega_moe_token_budget(v_131k, _FALLBACK_MOE_ARCH)
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                2047
            ):
                with pytest.raises(ValueError, match="2048"):
                    hook.validate_mega_moe_token_budget(v_131k, _FALLBACK_MOE_ARCH)

        # 2) Same 131K/262K pool with EAGLE draft_tokens=6 -> 2048 * 6 = 12288
        v_131k_eagle = _budget_view(
            tp_size=8,
            attn_dp_size=8,
            max_running_requests=None,
            decode_max_bs=32,
            speculative_algorithm="EAGLE",
            speculative_num_draft_tokens=6,
            speculative_eagle_topk=1,
            disaggregation_mode="decode",
        )
        v_131k_eagle.max_total_tokens = 131072
        v_131k_eagle.context_length = 262144
        with patch.object(hook, "resolving_view", return_value=v_131k_eagle):
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                12288
            ):
                hook.validate_mega_moe_token_budget(v_131k_eagle, _FALLBACK_MOE_ARCH)
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                8192
            ):
                with pytest.raises(ValueError, match="12288"):
                    hook.validate_mega_moe_token_budget(
                        v_131k_eagle, _FALLBACK_MOE_ARCH
                    )

        # 3) Unbounded pool (max_total_tokens=None), non-speculative -> 4096
        v_unbounded = _budget_view(
            tp_size=8,
            attn_dp_size=8,
            max_running_requests=None,
            decode_max_bs=64,
            speculative_algorithm=None,
            speculative_num_draft_tokens=None,
            speculative_eagle_topk=None,
            disaggregation_mode="decode",
        )
        with patch.object(hook, "resolving_view", return_value=v_unbounded):
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                8192
            ):
                hook.validate_mega_moe_token_budget(v_unbounded, _FALLBACK_MOE_ARCH)
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                2048
            ):
                with pytest.raises(ValueError, match="4096"):
                    hook.validate_mega_moe_token_budget(v_unbounded, _FALLBACK_MOE_ARCH)


def test_fp_matrix_cat2_tp8_dp4_attn_tp2_decode_and_prefill_sharding():
    """False-Positive Matrix ②: Under TP8/DP4 (attn_tp_size=2), each DP group's
    tokens scatter across its 2 EP ranks (2048 -> 1024 fits cap=1024;
    2049 -> 1025 fails) on both prefill and decode."""
    cap = 1024
    with (
        override_platform(is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False),
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(cap),
    ):
        # 1) Prefill TP8/DP4: 2048 per DP shard -> 1024 per EP rank passes
        v_pre_ok = _budget_view(
            tp_size=8,
            attn_dp_size=4,
            attn_cp_size=1,
            ep_size=8,
            chunked_prefill_size=2048,
            max_prefill_tokens=2048,
            disaggregation_mode="prefill",
        )
        with patch.object(hook, "resolving_view", return_value=v_pre_ok):
            hook.validate_mega_moe_token_budget(v_pre_ok, _FALLBACK_MOE_ARCH)

        # Prefill TP8/DP4 overflow: 2049 per DP shard -> ceil(2049/2)=1025 > 1024 fails
        v_pre_over = _budget_view(
            tp_size=8,
            attn_dp_size=4,
            attn_cp_size=1,
            ep_size=8,
            chunked_prefill_size=2049,
            max_prefill_tokens=2049,
            disaggregation_mode="prefill",
        )
        with patch.object(hook, "resolving_view", return_value=v_pre_over):
            with pytest.raises(ValueError, match="required_per_rank=1025"):
                hook.validate_mega_moe_token_budget(v_pre_over, _FALLBACK_MOE_ARCH)

        # 2) Decode TP8/DP4: 8192 global reqs -> 2048/DP -> 1024/EP == cap passes
        v_dec_ok = _budget_view(
            tp_size=8,
            attn_dp_size=4,
            attn_cp_size=1,
            ep_size=8,
            max_running_requests=8192,
            decode_max_bs=2048,
            speculative_algorithm=None,
            speculative_num_draft_tokens=None,
            speculative_eagle_topk=None,
            disaggregation_mode="decode",
        )
        with patch.object(hook, "resolving_view", return_value=v_dec_ok):
            hook.validate_mega_moe_token_budget(v_dec_ok, _FALLBACK_MOE_ARCH)

        # Decode TP8/DP4 overflow: 8196 global reqs -> ceil_align(2049, 2)=2050/DP -> 1025/EP > 1024
        v_dec_over = _budget_view(
            tp_size=8,
            attn_dp_size=4,
            attn_cp_size=1,
            ep_size=8,
            max_running_requests=8196,
            decode_max_bs=2050,
            speculative_algorithm=None,
            speculative_num_draft_tokens=None,
            speculative_eagle_topk=None,
            disaggregation_mode="decode",
        )
        with patch.object(hook, "resolving_view", return_value=v_dec_over):
            with pytest.raises(ValueError, match="1025"):
                hook.validate_mega_moe_token_budget(v_dec_over, _FALLBACK_MOE_ARCH)


def test_fp_matrix_cat3_pp_dynamic_chunking_honors_max_prefill_buffer_tokens():
    """False-Positive Matrix ③: pp_size > 1 with enable_dynamic_chunking=True
    must not early-return past max_prefill_buffer_tokens(): legal budgets pass,
    while overflows beyond the 1.25x probe / max_prefill_tokens ceiling fail."""
    with override_platform(is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False):
        # 1) 1.25x probe ceiling: chunk=1024, max_prefill_tokens=1024 -> ceiling=1280
        v_probe = _budget_view(
            tp_size=1,
            attn_dp_size=1,
            ep_size=1,
            pp_size=2,
            enable_dynamic_chunking=True,
            chunked_prefill_size=1024,
            max_prefill_tokens=1024,
            disaggregation_mode="prefill",
        )
        with patch.object(hook, "resolving_view", return_value=v_probe):
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                1280
            ):
                hook.validate_mega_moe_token_budget(v_probe, _FALLBACK_MOE_ARCH)
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                1279
            ):
                with pytest.raises(ValueError, match="required_per_rank=1280"):
                    hook.validate_mega_moe_token_budget(v_probe, _FALLBACK_MOE_ARCH)

        # 2) max_prefill_tokens ceiling > 1.25x chunk: chunk=1024, max_prefill=4096 -> 4096
        v_max = _budget_view(
            tp_size=8,
            attn_dp_size=8,
            ep_size=8,
            pp_size=2,
            enable_dynamic_chunking=True,
            chunked_prefill_size=1024,
            max_prefill_tokens=4096,
            disaggregation_mode="prefill",
        )
        with patch.object(hook, "resolving_view", return_value=v_max):
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                4096
            ):
                hook.validate_mega_moe_token_budget(v_max, _FALLBACK_MOE_ARCH)
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                4095
            ):
                with pytest.raises(ValueError, match="required_per_rank=4096"):
                    hook.validate_mega_moe_token_budget(v_max, _FALLBACK_MOE_ARCH)


def test_fp_matrix_cat4_cp_strategies_inactive_bounds_and_non_megamoe_roles():
    """False-Positive Matrix ④: Active CP, interleave physical alignment,
    CP-inactive unsharded bounds (pp_stage_cp_min_tokens, zigzag, attn_cp_size=1),
    and non-MegaMoE prefill / decode role isolation."""
    with override_platform(is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False):
        # 1) Active prefill CP: cp=8, tp=8, prefill_max_bs=32768 -> 4096/rank
        v_cp = _budget_view(
            tp_size=8,
            attn_dp_size=1,
            attn_cp_size=8,
            enable_prefill_cp=True,
            chunked_prefill_size=16384,
            max_prefill_tokens=16384,
            prefill_backend=Backend.BREAKABLE,
            prefill_max_bs=32768,
            prefill_bs=[4096, 32768],
            disaggregation_mode="prefill",
        )
        with patch.object(hook, "resolving_view", return_value=v_cp):
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                4095
            ):
                with pytest.raises(ValueError, match="required_per_rank=4096"):
                    hook.validate_mega_moe_token_budget(v_cp, _FALLBACK_MOE_ARCH)
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                4096
            ):
                hook.validate_mega_moe_token_budget(v_cp, _FALLBACK_MOE_ARCH)

        # 2) Interleave physical alignment: cp=8, chunk=8196 -> ceil(8196/8)=1025 -> 1032
        v_interleave = _budget_view(
            tp_size=8,
            attn_dp_size=1,
            attn_cp_size=8,
            enable_prefill_cp=True,
            chunked_prefill_size=8196,
            max_prefill_tokens=16384,
            prefill_backend=Backend.BREAKABLE,
            prefill_max_bs=8196,
            prefill_bs=[4096, 8196],
            disaggregation_mode="prefill",
        )
        v_interleave.cp_strategy = "interleave"
        v_interleave.pp_stage_cp_min_tokens = 0
        with patch.object(hook, "resolving_view", return_value=v_interleave):
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                1031
            ):
                with pytest.raises(ValueError, match="required_per_rank=1032"):
                    hook.validate_mega_moe_token_budget(
                        v_interleave, _FALLBACK_MOE_ARCH
                    )
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                1032
            ):
                hook.validate_mega_moe_token_budget(v_interleave, _FALLBACK_MOE_ARCH)

        # 3) Interleave with pp_stage_cp_min_tokens=4096 -> 4095 tokens run unsharded
        v_cp_min = _budget_view(
            tp_size=8,
            attn_dp_size=1,
            attn_cp_size=8,
            enable_prefill_cp=True,
            chunked_prefill_size=16384,
            max_prefill_tokens=16384,
            disaggregation_mode="prefill",
        )
        v_cp_min.cp_strategy = "interleave"
        v_cp_min.pp_stage_cp_min_tokens = 4096
        with patch.object(hook, "resolving_view", return_value=v_cp_min):
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                4094
            ):
                with pytest.raises(ValueError, match="required_per_rank=4095"):
                    hook.validate_mega_moe_token_budget(v_cp_min, _FALLBACK_MOE_ARCH)
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                4095
            ):
                hook.validate_mega_moe_token_budget(v_cp_min, _FALLBACK_MOE_ARCH)

        # 4) Zigzag CP can fall back to unsharded prefill for the full chunk
        v_zigzag = _budget_view(
            tp_size=8,
            attn_dp_size=1,
            attn_cp_size=8,
            enable_prefill_cp=True,
            chunked_prefill_size=8192,
            max_prefill_tokens=16384,
            disaggregation_mode="prefill",
        )
        v_zigzag.cp_strategy = "zigzag"
        with patch.object(hook, "resolving_view", return_value=v_zigzag):
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                8191
            ):
                with pytest.raises(ValueError, match="required_per_rank=8192"):
                    hook.validate_mega_moe_token_budget(v_zigzag, _FALLBACK_MOE_ARCH)
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                8192
            ):
                hook.validate_mega_moe_token_budget(v_zigzag, _FALLBACK_MOE_ARCH)

        # 5) enable_prefill_cp=True with attn_cp_size=1 (CP inactive: pure TP align 1025 -> 1032)
        v_cp1 = _budget_view(
            tp_size=8,
            attn_dp_size=1,
            attn_cp_size=1,
            enable_prefill_cp=True,
            chunked_prefill_size=1025,
            max_prefill_tokens=16384,
            disaggregation_mode="prefill",
        )
        with patch.object(hook, "resolving_view", return_value=v_cp1):
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                1031
            ):
                with pytest.raises(ValueError, match="required_per_rank=1032"):
                    hook.validate_mega_moe_token_budget(v_cp1, _FALLBACK_MOE_ARCH)
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                1032
            ):
                hook.validate_mega_moe_token_budget(v_cp1, _FALLBACK_MOE_ARCH)

        # 6) Non-MegaMoE prefill node & MegaMoE decode node role isolation
        p_view = _budget_view(
            moe_a2a_backend="none",
            disaggregation_mode="prefill",
            chunked_prefill_size=32768,
            max_prefill_tokens=32768,
        )
        with (
            patch.object(hook, "resolving_view", return_value=p_view),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(64),
        ):
            hook.validate_mega_moe_token_budget_for_model(p_view)

        d_view = _budget_view(
            moe_a2a_backend="megamoe",
            disaggregation_mode="decode",
            chunked_prefill_size=32768,
            max_prefill_tokens=32768,
            max_running_requests=512,
            attn_dp_size=8,
            tp_size=8,
            decode_max_bs=32,
            speculative_algorithm="EAGLE",
            speculative_num_draft_tokens=6,
            speculative_eagle_topk=1,
        )
        with (
            patch.object(hook, "resolving_view", return_value=d_view),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(384),
        ):
            hook.validate_mega_moe_token_budget(d_view, _FALLBACK_MOE_ARCH)


def test_decode_verify_eager_pool_adaptive_spec_and_dp_semantics(tmp_path):
    """Covers eager verify pool bounds, eagle_topk > draft_tokens,
    max_running_requests < attn_dp_size, --speculative-adaptive candidate steps,
    and single-division DP semantics with default max_prefill_tokens=16384."""
    with override_platform(is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False):
        # 1) verify_width = max(draft_tokens, eagle_topk): topk=8 > draft=4 -> 64*8=512
        v_topk = _budget_view(
            tp_size=8,
            attn_dp_size=8,
            max_running_requests=512,
            decode_max_bs=32,
            speculative_algorithm="EAGLE",
            speculative_num_draft_tokens=4,
            speculative_eagle_topk=8,
            disaggregation_mode="decode",
        )
        with (
            patch.object(hook, "resolving_view", return_value=v_topk),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(511),
        ):
            with pytest.raises(ValueError, match="512"):
                hook.validate_mega_moe_token_budget(v_topk, _FALLBACK_MOE_ARCH)

        # 2) max_running_requests < attn_dp_size -> max(1, 4 // 8) * 6 = 6
        v_tiny = _budget_view(
            tp_size=8,
            attn_dp_size=8,
            max_running_requests=4,
            decode_max_bs=0,
            decode_backend=Backend.DISABLED,
            speculative_algorithm="EAGLE",
            speculative_num_draft_tokens=6,
            speculative_eagle_topk=1,
            disaggregation_mode="decode",
        )
        with (
            patch.object(hook, "resolving_view", return_value=v_tiny),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(5),
        ):
            with pytest.raises(ValueError, match="6"):
                hook.validate_mega_moe_token_budget(v_tiny, _FALLBACK_MOE_ARCH)

        # 3) --speculative-adaptive: default max step 7 -> verify_width=8 (64*8=512);
        #    custom config max step 10 -> verify_width=11 (64*11=704).
        v_adapt = _budget_view(
            tp_size=8,
            attn_dp_size=1,
            max_running_requests=64,
            decode_max_bs=64,
            decode_bs=[1, 8, 64],
            speculative_algorithm="EAGLE",
            speculative_num_draft_tokens=4,
            speculative_eagle_topk=1,
            disaggregation_mode="decode",
        )
        v_adapt.speculative_adaptive = True
        v_adapt.speculative_adaptive_config = None
        v_adapt.moe_dense_tp_size = None
        v_adapt.enable_dp_lm_head = False
        v_adapt.disable_attn_tp_gather = False
        _check_eq(hook.mega_moe_decode_tokens_per_rank(v_adapt), 512)
        _check_eq(hook.flydsl_decode_tokens_per_rank(v_adapt), 512)
        _check_eq(hook._eagle_draft_extend_graph_rows(v_adapt), 512)

        with patch.object(hook, "resolving_view", return_value=v_adapt):
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                511
            ):
                with pytest.raises(ValueError, match="512"):
                    hook.validate_mega_moe_token_budget(v_adapt, _FALLBACK_MOE_ARCH)
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                512
            ):
                hook.validate_mega_moe_token_budget(v_adapt, _FALLBACK_MOE_ARCH)

        custom_cfg = tmp_path / "adaptive.json"
        custom_cfg.write_text(
            json.dumps({"1": {"candidate_steps": [1, 4, 10]}}), encoding="utf-8"
        )
        v_adapt.speculative_adaptive_config = str(custom_cfg)
        _check_eq(hook.mega_moe_decode_tokens_per_rank(v_adapt), 704)

        # 4) handle_data_parallelism divides chunked_prefill_size once (16384 -> 2048)
        #    while default max_prefill_tokens=16384 must not falsely reject cap=8192.
        args = ServerArgs(
            model_path="dummy",
            moe_a2a_backend="megamoe",
            tp_size=8,
            attn_dp_size=8,
            ep_size=8,
            chunked_prefill_size=16384,
            max_prefill_tokens=16384,
            max_running_requests=512,
            speculative_algorithm="EAGLE",
            speculative_num_draft_tokens=6,
            speculative_eagle_topk=1,
            quantization="modelopt_mixed",
        )
        args._raw_input = {}
        args._resolved_overrides = []
        args._cuda_graph_config_locked = set()
        declare_resolution(
            args,
            "test_init_cg",
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(backend=Backend.FULL, max_bs=32, bs=[1, 8, 32]),
                prefill=PhaseConfig(
                    backend=Backend.BREAKABLE, max_bs=16384, bs=[16384]
                ),
            ),
        )
        handle_data_parallelism(args)
        cfg = hook.resolving_view(args)
        _check_eq(cfg.chunked_prefill_size, 2048)
        _check_eq(cfg.max_running_requests, 512)

        with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(8192):
            hook.validate_mega_moe_token_budget(args, _FALLBACK_MOE_ARCH)
        with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(2047):
            with pytest.raises(ValueError, match="required_per_rank=2048"):
                hook.validate_mega_moe_token_budget(args, _FALLBACK_MOE_ARCH)


def test_pipeline_two_stage_order_and_end_to_end_resolve_once(tmp_path):
    """Verifies pipeline.run_resolution_pipeline runs
    validate_mega_moe_token_budget_for_model both after speculative resolution
    and at pipeline end after finalize_prefill_token_budget, and exercises a
    full end-to-end ServerArgs.resolve_once() on a local modelopt_mixed
    sidecar checkpoint."""
    src = inspect.getsource(pipeline.run_resolution_pipeline)
    first_call = "run_hook(validate_mega_moe_token_budget_for_model, server_args)"
    first_idx = src.find(first_call)
    finalize_cg_idx = src.find(
        "finalize_cuda_graph_prefill_max_context(server_args)", first_idx
    )
    finalize_prefill_idx = src.find(
        "finalize_prefill_token_budget(server_args)", finalize_cg_idx
    )
    deepep_idx = src.find(
        "run_hook(validate_deepep_v2_dispatch_token_budget, server_args)",
        finalize_prefill_idx,
    )
    second_idx = src.find(first_call, deepep_idx)
    _check(first_idx != -1, "first validate_mega_moe_token_budget_for_model missing")
    _check(
        first_idx < finalize_cg_idx < finalize_prefill_idx < deepep_idx < second_idx,
        f"expected second-stage mega_moe validation after deepep_v2: "
        f"{(first_idx, finalize_cg_idx, finalize_prefill_idx, deepep_idx, second_idx)}",
    )

    # 1) Late prefill CG / finalize_prefill_token_budget expansion caught by stage 2
    with override_platform(is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False):
        args = ServerArgs(
            model_path="/tmp/nonexistent_moe_model",
            moe_a2a_backend="megamoe",
            tp_size=8,
            attn_dp_size=8,
            ep_size=8,
            chunked_prefill_size=2048,
            max_prefill_tokens=2048,
            max_running_requests=256,
            quantization="modelopt_mixed",
            disaggregation_mode="null",
        )
        args._raw_input = {}
        args._resolved_overrides = []
        declare_resolution(
            args,
            "stage1_init",
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(backend=Backend.FULL, max_bs=32, bs=[32]),
                prefill=PhaseConfig(backend=Backend.BREAKABLE, max_bs=2048, bs=[2048]),
            ),
        )
        mc = NS(
            hf_config=_moe_hf_config(
                qcfg={
                    "quant_algo": "MIXED_PRECISION",
                    "quantized_layers": {
                        "model.layers.3.mlp.experts.0.gate_proj": {
                            "quant_algo": "NVFP4"
                        }
                    },
                }
            ),
            hf_quant_config={},
            is_fp4_experts=False,
            quantization="modelopt_mixed",
        )
        with (
            patch.object(hook, "model_config_of", return_value=mc),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(4096),
        ):
            hook.validate_mega_moe_token_budget_for_model(args)
            declare_resolution(
                args,
                "late_capability_adjustment",
                chunked_prefill_size=6144,
                cuda_graph_config=with_phase(
                    hook.resolving_view(args).cuda_graph_config,
                    Phase.PREFILL,
                    max_bs=6144,
                    bs=[2048, 6144],
                ),
            )
            pipeline.finalize_prefill_token_budget(args)
            _check_eq(hook.resolving_view(args).max_prefill_tokens, 6144)
            with pytest.raises(ValueError, match="required_per_rank=6144"):
                hook.validate_mega_moe_token_budget_for_model(args)

    # 2) End-to-end ServerArgs.resolve_once() (run_resolution_pipeline) on a
    #    real local checkpoint with sidecar hf_quant_config.json (modelopt_mixed)
    ckpt_dir = tmp_path / "mini_deepseek_v3_nvfp4"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV3ForCausalLM"],
                "model_type": "deepseek_v3",
                "hidden_size": 16,
                "intermediate_size": 32,
                "moe_intermediate_size": 32,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "num_hidden_layers": 2,
                "n_routed_experts": 8,
                "n_shared_experts": 1,
                "num_experts_per_tok": 2,
                "first_k_dense_replace": 1,
                "vocab_size": 128,
                "max_position_embeddings": 262144,
                "kv_lora_rank": 8,
                "q_lora_rank": 8,
                "qk_nope_head_dim": 8,
                "qk_rope_head_dim": 8,
                "v_head_dim": 8,
                "topk_method": "greedy",
                "scoring_func": "softmax",
            }
        ),
        encoding="utf-8",
    )
    (ckpt_dir / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "producer": {"name": "modelopt"},
                "quantization": {
                    "quant_algo": "MIXED_PRECISION",
                    "kv_cache_quant_algo": "FP8",
                    "quantized_layers": {
                        "model.layers.1.mlp.experts.0.gate_proj": {
                            "quant_algo": "NVFP4"
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    with override_platform(
        is_cuda=True, is_sm90=False, is_sm100=True, is_blackwell=True, is_hip=False
    ):
        # Omitted max_running_requests with max_total_tokens=131072 / ctx=262144 -> 2048:
        # cap=2048 passes full run_resolution_pipeline!
        with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(2048):
            sa_ok = ServerArgs(
                model_path=str(ckpt_dir),
                device="cuda",
                moe_a2a_backend="megamoe",
                tp_size=8,
                attn_dp_size=8,
                ep_size=8,
                chunked_prefill_size=16384,
                max_total_tokens=131072,
                quantization="modelopt_mixed",
                attention_backend="trtllm_mla",
            )
            sa_ok.resolve_once()
            _check(getattr(sa_ok, "_resolution_finished", False) is True)

        # Undersized cap=1024 is caught by run_resolution_pipeline on sidecar NVFP4!
        with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(1024):
            sa_fail = ServerArgs(
                model_path=str(ckpt_dir),
                device="cuda",
                moe_a2a_backend="megamoe",
                tp_size=8,
                attn_dp_size=8,
                ep_size=8,
                chunked_prefill_size=16384,
                max_total_tokens=131072,
                quantization="modelopt_mixed",
                attention_backend="trtllm_mla",
            )
            with pytest.raises(ValueError, match="2048"):
                sa_fail.resolve_once()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
