# SPDX-License-Identifier: Apache-2.0
"""Gate the MiniMax-M3.1 Quark TP4 operator set on gfx950."""

from __future__ import annotations

import logging
import os
from functools import lru_cache

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Local (N, K) for the TP4 attention, expert-shared, dense and draft projections.
# A missing mode or physical M anywhere makes the original layout the only safe
# choice for the entire load. After repacking we cannot call a row-major fallback.
_MXFP8_SHAPES = frozenset(
    {
        (1280, 6144),
        (1536, 6144),
        (2304, 6144),
        (2560, 6144),
        (6144, 768),
        (6144, 2048),
        (6144, 3072),
        (6144, 6144),
        (6144, 8192),
    }
)


def _projection_blocker(gemm) -> str | None:
    # API 2 also covers wheels released before the standard shape query.
    shapes = getattr(gemm, "mxfp8_linear_shapes", None)
    if shapes is None:
        shapes = getattr(gemm, "tuned_shapes", None)
    if not callable(shapes):
        return "missing MXFP8 shape query"
    missing = _MXFP8_SHAPES.difference(shapes())
    if missing:
        return f"missing packed MXFP8 coverage for {sorted(missing)}"
    return None


def _is_m31_quark(hf_config) -> bool:
    from sglang.srt.arg_groups.model_overrides.minimax_m3_hip import is_m31_quark_export

    archs = getattr(hf_config, "architectures", None)
    if not archs or archs[0] != "MiniMaxM3SparseForConditionalGeneration":
        return False
    text = getattr(hf_config, "text_config", hf_config)
    return is_m31_quark_export(hf_config) and all(
        (text.get(key) if isinstance(text, dict) else getattr(text, key, None))
        == expected
        for key, expected in (
            ("hidden_size", 6144),
            ("num_hidden_layers", 60),
            ("num_attention_heads", 64),
            ("num_key_value_heads", 4),
            ("head_dim", 128),
            ("vocab_size", 200064),
            ("num_local_experts", 128),
            ("num_experts_per_tok", 4),
            ("hidden_act", "swigluoai"),
        )
    )


def _compatible(cfg, hf_config, quantization) -> bool:
    """Accept unresolved defaults or their M3.1 values, never override a user choice."""
    from sglang.srt.arg_groups.model_override_base import attention_backends_of

    if (
        quantization != "quark"
        or getattr(cfg, "_quantization_explicitly_unset", False)
        or cfg.dtype not in ("auto", "bfloat16")
        or cfg.tp_size != 4
        or cfg.nnodes != 1
        or cfg.pp_size != 1
        or cfg.dp_size != 1
        or cfg.ep_size != 1
        or cfg.moe_dp_size != 1
        or cfg.attn_dp_size != 1
        or cfg.attn_cp_size != 1
        or cfg.dcp_size != 1
        or cfg.disaggregation_mode != "null"
        or cfg.enable_lora
        or cfg.lora_paths
        or cfg.enable_amd_monokernel
        or cfg.enable_layernorm_sp
        or cfg.enable_attn_tp_input_scattered
        or cfg.enable_torch_compile
        or cfg.enable_two_batch_overlap
        or cfg.enable_single_batch_overlap
        or cfg.enable_hisparse
        or cfg.enable_dynamic_chunking
        or (
            cfg.chunked_prefill_size is not None
            and not 1 <= cfg.chunked_prefill_size <= 32768
        )
        or (cfg.max_prefill_tokens is not None and cfg.max_prefill_tokens > 32768)
        or cfg.moe_runner_backend not in ("auto", "aiter")
        or cfg.moe_a2a_backend not in (None, "none")
        or cfg.fp8_gemm_runner_backend not in ("auto", "aiter")
        or any(
            backend not in (None, "triton") for backend in attention_backends_of(cfg)
        )
    ):
        return False

    # fp8_e4m3 is the effective dtype sentinel for the packed NVFP4 target
    # pool. Only the dense DSpark draft stores FP8 pages.
    if (
        cfg.page_size not in (None, 128)
        or cfg.kv_cache_dtype not in ("auto", "fp8_e4m3")
        or cfg.speculative_draft_kv_cache_dtype not in (None, "auto", "fp8_e4m3")
        or cfg.speculative_draft_attention_backend not in (None, "triton")
        or cfg.speculative_algorithm != "DSPARK"
        or not cfg.speculative_use_block_verification
        or cfg.speculative_dspark_block_size != 7
        or cfg.speculative_num_draft_tokens not in (None, 8)
        or cfg.speculative_adaptive
    ):
        return False

    graph = cfg.cuda_graph_config
    if isinstance(graph, dict):
        # A raw JSON graph request has not passed the normal resolver yet.
        return False
    if graph is None and (cfg.disable_cuda_graph or cfg.disable_prefill_cuda_graph):
        return False
    backend = graph.prefill.backend if graph else cfg.cuda_graph_backend_prefill
    limit = graph.prefill.max_bs if graph else cfg.cuda_graph_max_bs_prefill
    if backend not in (None, "breakable") or limit not in (None, 2048):
        return False
    return _is_m31_quark(hf_config)


def _environment_compatible() -> bool:
    allowed = envs.SGLANG_PLUGINS.get()
    quick_reduce = envs.SGLANG_ENABLE_MINIMAX_M3_AMD_QUICK_REDUCE_INT4
    return (
        envs.SGLANG_USE_AITER.get()
        and envs.SGLANG_MINIMAX_M3_AMD_KV_FORMAT.get().strip().lower()
        in ("auto", "nvfp4")
        and envs.SGLANG_RAGGED_VERIFY_MODE.get() == "static"
        and not (quick_reduce.is_set() and quick_reduce.get())
        and os.environ.get("ROCM_QUICK_REDUCE_QUANTIZATION", "NONE").upper() == "NONE"
        and (
            not allowed
            or "sgl_amd_mono" in {name.strip() for name in allowed.split(",")}
        )
    )


def _kernels_ready(world_size: int) -> bool:
    from sglang.kernels.plugin_kernels.amd import minimax_m31 as mono

    try:
        # Resolve the entire serving path before converting the first weight.
        gemm = mono.gemm()
        if reason := _projection_blocker(gemm.linear):
            logger.warning("MiniMax-M3.1 TP4 disabled: %s", reason)
            return False
        # These optional imports for linear-only users are required by DSpark.
        for name in ("concat", "draft_head", "gate_up", "lm_head", "vocab_project"):
            if getattr(gemm, name, None) is None:
                raise ImportError(f"missing MiniMax GEMM operation {name}")
        mono.attention()
        mono.moe()
        mono.norm()
        mono.sampling()
        mono.comm(world_size)
    except (ImportError, OSError) as exc:
        logger.warning("MiniMax-M3.1 TP4 disabled: %s", exc)
        return False
    return True


def _enabled(cfg, hf_config, quantization) -> bool:
    from sglang.srt.runtime_context import get_platform

    return (
        get_platform().is_hip
        and _environment_compatible()
        and _compatible(cfg, hf_config, quantization)
        and _kernels_ready(cfg.tp_size)
    )


def _runtime_enabled(server_args) -> bool:
    from sglang.srt.arg_groups.model_override_base import resolved_view

    cfg = resolved_view(server_args)
    model = getattr(cfg, "_model_config", None)
    if model is None:
        return False
    return _enabled(
        cfg, model.hf_config, cfg.quantization or getattr(model, "quantization", None)
    )


@lru_cache(maxsize=1)
def _published_enabled(model_namespace) -> bool:
    # Each publish (including overrides) creates a fresh model namespace.
    # This call sits on every layer of the verification path.
    from sglang.srt.runtime_context import get_server_args

    return _runtime_enabled(get_server_args())


def tp4_enabled(server_args=None, *, hf_config=None, quantization=None) -> bool:
    """Use the same check for argument resolution and the published target model."""
    if not envs.SGLANG_ENABLE_AMD_MONO_RUNTIME_M31_OPTIMIZATION.get():
        return False
    if hf_config is not None:
        # The override provider passes its effective view before the model
        # config and KV pool exist. Never build a ModelConfig recursively here.
        if server_args is None:
            from sglang.srt.arg_groups.model_override_base import resolved_view
            from sglang.srt.runtime_context import get_server_args

            try:
                server_args = resolved_view(get_server_args())
            except ValueError:  # No published configuration to check against.
                return False
        return _enabled(
            server_args, hf_config, quantization or server_args.quantization
        )
    if server_args is not None:
        return _runtime_enabled(server_args)

    from sglang.srt.runtime_context import get_model

    try:
        namespace = get_model()
    except ValueError:  # Called before runtime publication.
        return False
    return _published_enabled(namespace)
