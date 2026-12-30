from __future__ import annotations

import json
import logging
import os
from typing import Any

from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.connector import ConnectorType, parse_connector_type
from sglang.srt.environ import envs
from sglang.srt.hf_transformers import get_config
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)

MUSE_SPARK_ARCHITECTURES = ("MuseSparkForConditionalGeneration",)

MUSE_SPARK_CHAT_TEMPLATE_FILE = "chat_template.jinja"

# Graph-pool and KV-sizing switches the reference launcher (sglang_meta) sets.
MUSE_SPARK_ENV_DEFAULTS = (
    (envs.SGLANG_ENABLE_CUDA_GRAPH_DEDUP, True),
    (envs.SGLANG_ENABLE_GRAPH_POOL_BORROW, True),
    (envs.SGLANG_ENABLE_GRAPH_POOL_PRECARVE, True),
    (envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS, False),
)

# Token counts of the breakable prefill graphs on gfx942 (MI300X / MI325X). An eager prefill
# this short spends more time launching kernels on the host than running them; longer
# prefills stay eager.
MUSE_SPARK_GFX942_PREFILL_GRAPH_TOKENS = (
    4, 8, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 256,
)  # fmt: skip

# Hopper (SM90) serving path, applied with SGLANG_MUSE_SPARK_HOPPER_KERNELS on;
# see "H200 configuration" in docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx.
MUSE_SPARK_SM90_ENV_DEFAULTS = ((envs.SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH, True),)


def _muse_spark_arch_of(hf_config: Any) -> str | None:
    architectures = getattr(hf_config, "architectures", None) or []
    arch = architectures[0] if architectures else ""
    return arch if arch in MUSE_SPARK_ARCHITECTURES else None


def apply_muse_spark_env_defaults(server_args: Any) -> None:
    """Muse Spark launch and environment defaults; explicit values take precedence.

    Runs before handle_gpu_memory_settings, whose mem-fraction heuristic reads
    the post-capture switch.
    """
    cfg = resolving_view(server_args)
    if parse_connector_type(cfg.model_path) == ConnectorType.INSTANCE:
        return
    config_kwargs = {}
    if cfg.decrypted_config_file and cfg.decrypted_config_file.strip():
        config_kwargs["_configuration_file"] = cfg.decrypted_config_file.strip()
    hf_config = get_config(
        cfg.model_path,
        trust_remote_code=cfg.trust_remote_code,
        revision=cfg.revision,
        model_config_parser=cfg.model_config_parser,
        **config_kwargs,
    )
    arch = _muse_spark_arch_of(hf_config)
    if arch is None:
        return

    _apply_muse_spark_launch_defaults(server_args)

    # Runs before handle_deterministic_inference, which turns it on for RL targets.
    deterministic = (
        cfg.enable_deterministic_inference or cfg.rl_on_policy_target is not None
    )
    if (
        get_platform().is_sm90
        and deterministic
        and envs.SGLANG_MUSE_SPARK_HOPPER_KERNELS.get()
    ):
        # The Hopper path picks kernels and KV splits by batch shape, so a
        # request's output would depend on its batch.
        envs.SGLANG_MUSE_SPARK_HOPPER_KERNELS.set(False)
        logger.warning(
            "Set SGLANG_MUSE_SPARK_HOPPER_KERNELS=0 because deterministic inference "
            "is enabled: the Muse Spark Hopper kernels are not batch-invariant."
        )
    sm90 = get_platform().is_sm90 and envs.SGLANG_MUSE_SPARK_HOPPER_KERNELS.get()
    applied = []
    for field, value in MUSE_SPARK_ENV_DEFAULTS + (
        MUSE_SPARK_SM90_ENV_DEFAULTS if sm90 else ()
    ):
        if field.set_if_unset(value):
            applied.append(f"{field.name}={value}")
    if (
        sm90
        and cfg.nnodes == 1
        and cfg.tp_size > 1
        and "NCCL_CUMEM_ENABLE" not in os.environ
    ):
        # cuMem-backed NCCL buffers leave more memory for the KV cache
        os.environ["NCCL_CUMEM_ENABLE"] = "1"
        applied.append("NCCL_CUMEM_ENABLE=1")
    # The serialized NVFP4 checkpoint carries per-token activation scales.
    if (
        cfg.quantization == "modelopt_fp4"
        and envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.set_if_unset(True)
    ):
        applied.append("SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION=True")
    if applied:
        logger.info(f"{arch} environment defaults: {' '.join(applied)}")


def _use_gfx942_prefill_graph_default(cfg: Any) -> bool:
    """True only for the validated gfx942 Muse Spark recipes (TP4/EP4 and TP8/EP8, single
    node, no prefill-graph flag). Setting a prefill backend here counts as explicit, so the
    graph compatibility and disaggregation-role rules never re-check it; every opt-out they
    would otherwise apply (decode role, attention-DP, DCP/CP, DWDP, LoRA, two-batch overlap,
    all-to-all MoE backends) is therefore gated here instead."""
    return (
        not cfg.cuda_graph_config
        and not cfg.disable_cuda_graph
        and not cfg.disable_prefill_cuda_graph
        and cfg.cuda_graph_backend_prefill is None
        and cfg.cuda_graph_max_bs_prefill is None
        and cfg.cuda_graph_bs_prefill is None
        and cfg.cuda_graph_max_seq_len_prefill is None
        and cfg.cuda_graph_prefill_max_context is None
        and cfg.tp_size == cfg.ep_size
        and cfg.tp_size in (4, 8)
        and cfg.nnodes == 1
        and cfg.pp_size == cfg.dp_size == 1
        and cfg.attn_dp_size == 1
        and cfg.dcp_size == cfg.attn_cp_size == 1
        and cfg.dwdp_size <= 1
        and not cfg.enable_prefill_cp
        and cfg.disaggregation_mode != "decode"
        and not cfg.enable_two_batch_overlap
        and cfg.moe_a2a_backend in (None, "none")
        and not (cfg.enable_lora or (cfg.enable_lora is None and cfg.lora_paths))
    )


def _apply_muse_spark_launch_defaults(server_args: Any) -> None:
    """Keep the minimal recipe equivalent to explicit, hardware-tuned flags."""
    cfg = resolving_view(server_args)
    platform = get_platform()
    defaults = {}
    # ModelConfig handles both config.json and ModelOpt hf_quant_config.json,
    # including local paths whose directory names do not mention NVFP4.
    if cfg.quantization is None and not cfg._quantization_explicitly_unset:
        if model_config_of(server_args).quantization == "modelopt_fp4":
            defaults["quantization"] = "modelopt_fp4"
    quantization = defaults.get("quantization", cfg.quantization)
    if quantization == "modelopt_fp4" and cfg.moe_runner_backend == "auto":
        # TRT-LLM FP4 MoE supports data-center Blackwell (SM100/SM103),
        # not the SM120 consumer cards handled by the generic Cutlass default.
        if platform.is_sm100:
            defaults["moe_runner_backend"] = "flashinfer_trtllm"
        elif platform.is_sm90:
            defaults["moe_runner_backend"] = "marlin"
    if cfg.mem_fraction_static is None:
        if platform.is_blackwell:
            defaults["mem_fraction_static"] = 0.8
        elif platform.is_sm90:
            defaults["mem_fraction_static"] = 0.85
    if cfg.enable_megamoe_for_layernorm_sp is None:
        defaults["enable_megamoe_for_layernorm_sp"] = (
            platform.is_sm100
            and quantization == "modelopt_fp4"
            and cfg.disaggregation_mode != "decode"
            and cfg.enable_layernorm_sp
            and cfg.ep_size > 1
            and cfg.ep_size == cfg.tp_size
        )
    if platform.is_gfx942 and _use_gfx942_prefill_graph_default(cfg):
        defaults["cuda_graph_backend_prefill"] = Backend.BREAKABLE
        defaults["cuda_graph_bs_prefill"] = list(MUSE_SPARK_GFX942_PREFILL_GRAPH_TOKENS)
    if cfg.speculative_algorithm == "DFLASH" and cfg.speculative_draft_model_path:
        draft_config = get_config(
            cfg.speculative_draft_model_path,
            trust_remote_code=cfg.trust_remote_code,
            revision=cfg.speculative_draft_model_revision,
            model_override_args=json.loads(cfg.json_model_override_args),
            allow_legacy_dspine=cfg._allow_legacy_dspine,
        )
        if "DFlash2DraftModel" in (getattr(draft_config, "architectures", None) or []):
            if cfg.speculative_draft_attention_backend is None and (
                platform.is_sm100 or platform.is_sm90
            ):
                defaults["speculative_draft_attention_backend"] = "fa4"
            if (
                cfg.speculative_num_draft_tokens is None
                and cfg.speculative_dflash_block_size is None
            ):
                defaults["speculative_num_draft_tokens"] = 8
    if defaults:
        declare_resolution(server_args, "muse_spark_launch_defaults", **defaults)
        logger.info("Muse Spark launch defaults: %s", defaults)


def muse_spark_chat_template_default(server_args: Any) -> str | None:
    """The checkpoint's Jinja chat template when --chat-template is not set.

    Reads the memoised model configuration only, like the architecture parser
    defaults it is declared next to.
    """
    cfg = resolving_view(server_args)
    if cfg.chat_template is not None:
        return None
    model_config = getattr(server_args, "_model_config", None)
    if model_config is None:
        return None
    arch = _muse_spark_arch_of(model_config.hf_config)
    if arch is None:
        return None
    template = _checkpoint_file(model_config, MUSE_SPARK_CHAT_TEMPLATE_FILE)
    if template is not None:
        logger.info(f"Defaulting --chat-template to '{template}' for {arch}.")
        return template
    logger.warning(
        f"{arch} checkpoint has no {MUSE_SPARK_CHAT_TEMPLATE_FILE}; "
        "--chat-template stays unset."
    )
    return None


def _checkpoint_file(model_config: Any, filename: str) -> str | None:
    model_path = getattr(model_config, "model_path", None)
    if not model_path:
        return None
    if os.path.isdir(model_path):
        candidate = os.path.join(model_path, filename)
        return candidate if os.path.isfile(candidate) else None
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(
            repo_id=model_path,
            filename=filename,
            revision=getattr(model_config, "revision", None),
        )
    except (OSError, ValueError, ImportError):
        return None
