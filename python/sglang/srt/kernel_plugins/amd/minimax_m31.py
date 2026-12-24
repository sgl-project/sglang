# SPDX-License-Identifier: Apache-2.0
"""Gate the MiniMax-M3.1 Quark TP4 and TP1 operator sets on gfx950."""

from __future__ import annotations

import logging
import os
from functools import lru_cache

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Packed projections and KV pages cannot be read by the generic implementation.
# Resolve the whole set before converting weights. The draft prefix commit and
# prefill page packer have layout-compatible fallbacks and are optional.
_REQUIRED_OPS = (
    "common.minimax_m31.hip_runtime",
    "gemm.minimax_m31.mxfp8",
    "gemm.minimax_m31.bf16.n50016_k6144",
    "gemm.minimax_m31.bf16.n50016_k6144.host",
    "gemm.minimax_m31.bf16.n200064_k256.host",
    "gemm.minimax_m31.bf16.concat_n1536_k30720.host",
    "gemm.minimax_m31.bf16.concat_n1536_k30720.comm",
    "gemm.minimax_m31.mxfp8.gateup_swiglu_n6144_k6144_i3072",
    "gemm.minimax_m31.mxfp8.n50016_k6144",
    "gemm.minimax_m31.mxfp8.qkv_peer_slab_n10240_k6144",
    "activation.minimax_m31.mxfp8.swiglu_oai_i3072",
    "attention.minimax_m31.nvfp4.sparse_decode_frozen",
    "attention.minimax_m31.nvfp4.sparse_decode_fused",
    "attention.minimax_m31.nvfp4.sparse_decode_fp8",
    "attention.minimax_m31.nvfp4.sparse_prefill_gqa16_d128_p128_top16",
    "attention.minimax_m31.nvfp4.mxfp8_qkv_norm_rope_insert_n2560_k6144_rot64_p128",
    "attention.minimax_m31.nvfp4.wr3_qkv_insert",
    "attention.minimax_m31.fp8.draft_prefix_gqa16_d128",
    "attention.minimax_m31.fp8.norm_rope_insert_d128_rot64.qkv_host",
    "indexer.minimax_m31.nvfp4.d128_p128_top16.prefill_top16",
    "indexer.minimax_m31.nvfp4.d128_p128_top16.score_decode",
    "indexer.minimax_m31.nvfp4.d128_p128_top16.split4_host",
    "indexer.minimax_m31.nvfp4.d128_p128_top16.wide_top16",
    "moe.minimax_m31.mxfp4.h6144_i768_e128_top4",
    "norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144",
    "norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.allreduce",
    "norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.allreduce_host",
    "norm.minimax_m31.mxfp8.gemma_rmsnorm_bf16_h6144",
    "norm.minimax_m31.mxfp8.allreduce_gemma_bf16_h6144",
    "comm.minimax_m31.int8.pull_collectives_ranks4_host",
    "comm.minimax_m31.int8.seq_parallel_handoffs_h6144_q2048_ranks4",
    "comm.minimax_m31.bf16.sdma_push_ranks4_hsa",
    "comm.minimax_m31.bf16.all_to_all_n50016_ranks4",
    "comm.minimax_m31.i64.all_gather_c7_ranks4",
    "comm.minimax_m31.i64.all_gather_sampler_c8_ranks4",
    "embedding.minimax_m31.mxfp8.vocab_gather_gemma_h6144",
    "embedding.minimax_m31.bf16.vocab_gather_h6144",
    "sampling.minimax_m31.f32.top_p_mask_v200064",
    "sampling.minimax_m31.bf16.gumbel_partials_bias_v200064_host",
    "sampling.minimax_m31.bf16.gumbel_combine_markov_embed_v200064_r256_host",
    "sampling.minimax_m31.bf16.markov_w2_gumbel_argmax",
)

# A TP1 rank, such as one stage of a PP4 prefill server, keeps the generic page and
# weight layouts. These operators serve its four KV and index heads in one call.
_TP1_REQUIRED_OPS = (
    "attention.minimax_m31.nvfp4.pack_nvfp4_prefill",
    "attention.minimax_m31.nvfp4.sparse_prefill_gqa16_d128_p128_top16",
    "indexer.minimax_m31.nvfp4.d128_p128_top16.prefill_top16",
)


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


def _has_complete_table(gemm) -> bool:
    shapes = getattr(gemm, "tuned_shapes", None)
    return callable(shapes) and _MXFP8_SHAPES.issubset(shapes())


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
        or cfg.disaggregation_mode == "prefill"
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
    if graph is None and cfg.disable_cuda_graph:
        return False
    # A PD decode server never prefills the target.
    if cfg.disaggregation_mode != "decode":
        if graph is None and cfg.disable_prefill_cuda_graph:
            return False
        backend = graph.prefill.backend if graph else cfg.cuda_graph_backend_prefill
        limit = graph.prefill.max_bs if graph else cfg.cuda_graph_max_bs_prefill
        if backend not in (None, "breakable") or limit not in (None, 2048):
            return False
    return _is_m31_quark(hf_config)


def _tp1_compatible(cfg, hf_config, quantization) -> bool:
    from sglang.srt.arg_groups.model_override_base import attention_backends_of

    return (
        quantization == "quark"
        and not getattr(cfg, "_quantization_explicitly_unset", False)
        and cfg.dtype in ("auto", "bfloat16")
        and cfg.tp_size == 1
        and cfg.dp_size == 1
        and cfg.ep_size == 1
        and cfg.attn_cp_size == 1
        and not cfg.enable_lora
        and not cfg.lora_paths
        and not cfg.enable_torch_compile
        and not cfg.enable_two_batch_overlap
        and not cfg.enable_hisparse
        and cfg.moe_runner_backend in ("auto", "aiter")
        and cfg.fp8_gemm_runner_backend in ("auto", "aiter")
        and all(backend in (None, "triton") for backend in attention_backends_of(cfg))
        and cfg.page_size in (None, 128)
        and cfg.kv_cache_dtype in ("auto", "fp8_e4m3")
        and _is_m31_quark(hf_config)
    )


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


def _kernels_ready(required_ops: tuple[str, ...]) -> bool:
    from sglang.kernels.arch import current_arch
    from sglang.srt.plugins import load_plugins

    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx950":
        return False

    try:
        from sglang.kernels.plugin_kernels.amd.ops import find_op
    except ModuleNotFoundError as exc:
        if exc.name != "sglang.kernels.plugin_kernels.amd.ops":
            raise
        return False

    # Idempotent for regular launches. Embedded engines may resolve arguments
    # before the usual worker entry point has loaded the general plugins.
    load_plugins()
    for name in required_ops:
        op, reason = find_op(name)
        if op is None:
            logger.warning("MiniMax-M3.1 operator set disabled: %s", reason)
            return False
        if name == "gemm.minimax_m31.mxfp8" and not _has_complete_table(op):
            logger.warning(
                "MiniMax-M3.1 operator set disabled: incomplete MXFP8 shape coverage"
            )
            return False
    return True


# TP size -> (configuration check, operators it needs).
_OPERATOR_SETS = {
    4: (_compatible, _REQUIRED_OPS),
    1: (_tp1_compatible, _TP1_REQUIRED_OPS),
}


def _enabled(tp_size: int, cfg, hf_config, quantization) -> bool:
    from sglang.srt.runtime_context import get_platform

    compatible, required_ops = _OPERATOR_SETS[tp_size]
    return (
        get_platform().is_hip
        and _environment_compatible()
        and compatible(cfg, hf_config, quantization)
        and _kernels_ready(required_ops)
    )


def _runtime_enabled(tp_size: int, server_args) -> bool:
    from sglang.srt.arg_groups.model_override_base import resolved_view

    cfg = resolved_view(server_args)
    model = getattr(cfg, "_model_config", None)
    if model is None:
        return False
    return _enabled(
        tp_size,
        cfg,
        model.hf_config,
        cfg.quantization or getattr(model, "quantization", None),
    )


@lru_cache(maxsize=2)
def _published_enabled(tp_size: int, model_namespace) -> bool:
    # Each publish (including overrides) creates a fresh model namespace.
    # This call sits on every layer of the verification path.
    from sglang.srt.runtime_context import get_server_args

    return _runtime_enabled(tp_size, get_server_args())


def tp4_enabled(server_args=None, *, hf_config=None, quantization=None) -> bool:
    """Use the same check for argument resolution and the published target model."""
    return _operator_set_enabled(4, server_args, hf_config, quantization)


def tp1_enabled(server_args=None, *, hf_config=None, quantization=None) -> bool:
    """Whether a TP1 rank prefills with the four-head operators and TP1 layouts."""
    return _operator_set_enabled(1, server_args, hf_config, quantization)


def _operator_set_enabled(tp_size: int, server_args, hf_config, quantization) -> bool:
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
            tp_size, server_args, hf_config, quantization or server_args.quantization
        )
    if server_args is not None:
        return _runtime_enabled(tp_size, server_args)

    from sglang.srt.runtime_context import get_model

    try:
        namespace = get_model()
    except ValueError:  # Called before runtime publication.
        return False
    return _published_enabled(tp_size, namespace)
