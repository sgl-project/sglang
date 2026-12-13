"""Config-time override declarations for nemotron_h."""

import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    is_attention_backend_not_set,
    model_config_of,
    resolving_view,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)


# Omni checkpoints wrap a NemotronH language model: Nemotron 3 Nano Omni ships
# as NemotronH_Nano_Omni_Reasoning_V3, Nemotron 3.5 Super VL as
# NemotronH_Omni_Reasoning_V3.
_OMNI_ARCHS = ("NemotronH_Nano_Omni_Reasoning_V3", "NemotronH_Omni_Reasoning_V3")


@_register_for(
    "NemotronHForCausalLM",
    "NemotronHPuzzleForCausalLM",
    *_OMNI_ARCHS,
)
def _nemotron_h_overrides(server_args: Any, hf_config: Any) -> dict:
    """NemotronH quantization / MoE runner / attention backend defaults
    (absorbed from the retired arg_groups/nemotron_h_hook.py; the mamba radix
    cache handling and the triton-backend assert stay in the arch branch)."""
    cfg = resolving_view(server_args)
    model_arch = hf_config.architectures[0]
    model_config = model_config_of(server_args)
    overrides: Dict[str, Any] = {}

    is_modelopt = model_config.quantization in [
        "modelopt",
        "modelopt_fp8",
        "modelopt_fp4",
        "modelopt_mixed",
    ]
    quantization = cfg.quantization
    if is_modelopt:
        language_config = (
            model_config.hf_text_config if model_arch in _OMNI_ARCHS else hf_config
        )
        assert language_config.mlp_hidden_act == "relu2"
        if model_config.quantization == "modelopt":
            quant_algo = model_config.hf_config.quantization_config["quant_algo"]
            if quant_algo == "MIXED_PRECISION":
                quantization = "modelopt_mixed"
            else:
                quantization = (
                    "modelopt_fp4" if quant_algo == "NVFP4" else "modelopt_fp8"
                )
        else:
            quantization = model_config.quantization
        overrides["quantization"] = quantization

    puzzle_layout = _puzzle_layout(model_config, hf_config, model_arch)
    uses_expert_remap = (
        cfg.enable_eplb
        or cfg.ep_num_redundant_experts > 0
        or cfg.init_expert_location != "trivial"
    )
    if uses_expert_remap:
        _validate_expert_remap(cfg, hf_config, model_arch, puzzle_layout)
    _validate_puzzle_modes(cfg, puzzle_layout)

    has_w4a16_moe_layers = False
    if is_modelopt and quantization == "modelopt_mixed":
        has_w4a16_moe_layers = any(
            info.get("quant_algo") == "W4A16_NVFP4" and ".experts." in name
            for name, info in hf_config.quantization_config.get(
                "quantized_layers", {}
            ).items()
        )

    if has_w4a16_moe_layers:
        if cfg.moe_a2a_backend != "none":
            raise ValueError("W4A16_NVFP4 MoE layers require --moe-a2a-backend=none.")
        # CuTe DSL supports BF16 activations with NVFP4 weights when opted in.
        use_cutedsl_w4a16 = (
            cfg.moe_runner_backend == "flashinfer_cutedsl"
            and get_platform().is_sm100
            and envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get()
        )
        use_lora_w4a16 = cfg.moe_runner_backend == "lora_marlin" or (
            cfg.moe_runner_backend == "lora_cutedsl" and get_platform().is_sm100
        )
        if (
            cfg.moe_runner_backend not in ("auto", "marlin")
            and not use_cutedsl_w4a16
            and not use_lora_w4a16
        ):
            raise ValueError(
                "W4A16_NVFP4 MoE layers require --moe-runner-backend=marlin, "
                "lora_marlin, lora_cutedsl (on SM100-family GPUs), or "
                "flashinfer_cutedsl on SM100-family GPUs with "
                "SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16=1."
            )
        if cfg.moe_runner_backend == "auto":
            overrides["moe_runner_backend"] = "marlin"
            logger.info(
                "Use marlin as MoE runner backend for "
                f"{model_arch} with W4A16_NVFP4 MoE layers"
            )
    elif (
        uses_expert_remap
        and cfg.moe_runner_backend == "auto"
        and get_platform().is_sm100
        and cfg.moe_a2a_backend == "none"
    ):
        # flashinfer_trtllm routes inside the kernel and cannot take the remap.
        overrides["moe_runner_backend"] = "flashinfer_trtllm_routed"
        logger.info(
            "Use flashinfer_trtllm_routed as MoE runner backend on sm100 for "
            f"{model_arch} with EPLB or redundant experts"
        )
    elif (is_modelopt or model_config.quantization is None) and (
        cfg.moe_runner_backend == "auto"
    ):
        if get_platform().is_hip and quantization == "modelopt_fp8":
            overrides["moe_runner_backend"] = "triton"
        elif get_platform().is_sm100 and cfg.moe_a2a_backend == "none":
            overrides["moe_runner_backend"] = "flashinfer_trtllm"
            logger.info(
                f"Use flashinfer_trtllm as MoE runner backend on sm100 for {model_arch}"
            )
        elif (
            (
                model_config.quantization in ("modelopt_fp4", "modelopt_mixed")
                or quantization == "modelopt_fp4"
            )
            and get_platform().is_cuda
            and (8, 0) <= get_platform().device_capability < (10, 0)
        ):
            overrides["moe_runner_backend"] = "marlin"
            logger.info(
                "Use marlin as MoE runner backend on SM80-SM90 for "
                f"{model_arch} {model_config.quantization}"
            )
        elif (
            model_arch == "NemotronH_Nano_Omni_Reasoning_V3"
            and get_platform().is_sm90
            and model_config.quantization is None
        ):
            # Nano Omni BF16 on Hopper keeps the auto (Triton) runner it had
            # before it was registered here, which is faster than
            # flashinfer_cutlass for it today.
            pass
        elif get_platform().is_cuda and get_platform().device_capability >= (8, 9):
            # FlashInfer builds its CUTLASS MoE only for SM89 and newer CUDA
            # GPUs; elsewhere (ROCm, SM80/SM86) keep the platform's auto runner.
            overrides["moe_runner_backend"] = "flashinfer_cutlass"

    if get_platform().is_blackwell and is_attention_backend_not_set(cfg):
        if cfg.speculative_algorithm is not None:
            speculative_algorithm = cfg.speculative_algorithm.upper()
            if get_platform().is_sm100 and cfg.speculative_eagle_topk in (
                None,
                1,
            ):
                overrides["attention_backend"] = "trtllm_mha"
                if cfg.page_size is None:
                    overrides["page_size"] = 64
                if cfg.mamba_radix_cache_strategy == "auto":
                    overrides["mamba_radix_cache_strategy"] = "extra_buffer"
                if (
                    cfg.speculative_draft_attention_backend is None
                    and speculative_algorithm in ("EAGLE", "NEXTN", "DSPARK")
                ):
                    overrides["speculative_draft_attention_backend"] = "trtllm_mha"
            else:
                overrides["attention_backend"] = "triton"
                if (
                    cfg.speculative_draft_attention_backend is None
                    and speculative_algorithm in ("EAGLE", "NEXTN", "DFLASH", "DSPARK")
                ):
                    overrides["speculative_draft_attention_backend"] = "flashinfer"
        elif get_platform().is_sm100:
            overrides["attention_backend"] = "trtllm_mha"
    return overrides


def _puzzle_layout(model_config: Any, hf_config: Any, model_arch: str) -> Any:
    """The Puzzle layout a launch builds, direct or inside an omni wrapper.

    The omni wrapper stores its language config under ``llm_config``; the
    established ``model_config.hf_text_config`` resolution returns that inner
    object. A config of the Puzzle class is gated under any architecture name,
    since a checkpoint whose ``architectures`` list was overridden still builds
    the same per-block layout. A wrapper whose language config is a plain
    NemotronHConfig has no block layout and is not gated here.
    """
    from sglang.srt.configs.nemotron_h import NemotronHPuzzleConfig

    if model_arch == "NemotronHPuzzleForCausalLM" or isinstance(
        hf_config, NemotronHPuzzleConfig
    ):
        return hf_config
    if model_arch in _OMNI_ARCHS:
        text_config = model_config.hf_text_config
        if isinstance(text_config, NemotronHPuzzleConfig):
            return text_config
    return None


def _expert_weight_shape(puzzle_layout: Any, layer_idx: int) -> tuple:
    """The (hidden, intermediate) shape of one MoE layer's routed expert weights."""
    layer_config = puzzle_layout.get_nemotron_h_config_for_layer(layer_idx)
    hidden = getattr(layer_config, "moe_latent_size", None) or layer_config.hidden_size
    return hidden, layer_config.moe_intermediate_size


def _pp_stage_layer_ranges(num_layers: int, pp_size: int) -> list:
    """The layer range each pipeline stage builds, by the model's own split rule."""
    from sglang.srt.distributed import get_pp_indices

    return [get_pp_indices(num_layers, rank, pp_size) for rank in range(pp_size)]


def _validate_expert_remap(
    cfg: Any, hf_config: Any, model_arch: str, puzzle_layout: Any = None
) -> None:
    if cfg.moe_runner_backend == "flashinfer_trtllm":
        raise ValueError(
            "flashinfer_trtllm routes inside the kernel and does not support EPLB or "
            "redundant experts on Nemotron-H; use "
            "--moe-runner-backend flashinfer_trtllm_routed."
        )
    if (
        cfg.enable_eplb
        and cfg.moe_runner_backend == "flashinfer_cutedsl"
        and cfg.moe_a2a_backend == "none"
    ):
        raise ValueError(
            "flashinfer_cutedsl without an a2a backend does not migrate its expert "
            "scales on EPLB rebalance; use --moe-runner-backend "
            "flashinfer_trtllm_routed or set --moe-a2a-backend."
        )
    if puzzle_layout is None and model_arch == "NemotronHPuzzleForCausalLM":
        puzzle_layout = hf_config
    if puzzle_layout is not None:
        num_routed_experts = {
            puzzle_layout.n_routed_experts_for_block(block, layer_idx)
            for layer_idx, block in enumerate(puzzle_layout.block_configs)
            if block["block_type"] == "moe"
        }
        if len(num_routed_experts) > 1:
            raise ValueError(
                "EPLB and redundant experts need the same routed expert count on "
                "every MoE layer, got "
                f"{sorted(num_routed_experts)}."
            )
        if cfg.enable_eplb:
            # A rebalance copies through scratch sized from the first layer of
            # its chunk (eplb/expert_location_updater.create_temp_buffers), and
            # each pipeline stage chunks only the layers it builds, so the
            # chunk boundaries follow the model's own split.
            moe_layer_ids = [
                layer_idx
                for layer_idx, block in enumerate(puzzle_layout.block_configs)
                if block["block_type"] == "moe"
            ]
            chunk = cfg.eplb_rebalance_layers_per_chunk or len(moe_layer_ids)
            for stage_start, stage_end in _pp_stage_layer_ranges(
                len(puzzle_layout.block_configs), cfg.pp_size
            ):
                stage_layer_ids = [
                    layer_idx
                    for layer_idx in moe_layer_ids
                    if stage_start <= layer_idx < stage_end
                ]
                for start in range(0, len(stage_layer_ids), chunk):
                    chunk_layer_ids = stage_layer_ids[start : start + chunk]
                    shapes = {
                        _expert_weight_shape(puzzle_layout, layer_idx)
                        for layer_idx in chunk_layer_ids
                    }
                    if len(shapes) > 1:
                        raise ValueError(
                            "EPLB sizes each rebalance chunk's expert-weight scratch "
                            "from the chunk's first layer, so the layers of one "
                            f"chunk must share one expert weight shape; layers "
                            f"{chunk_layer_ids} resolve {sorted(shapes)}. Set "
                            "--eplb-rebalance-layers-per-chunk 1, or disable "
                            "--enable-eplb."
                        )


# The per-token expert-distribution recorder
# (eplb/expert_distribution._DetailSinglePassGatherer) stores this many top-k
# columns per token.
_PER_TOKEN_RECORDER_TOP_K_COLUMNS = 8

# LoRA targets that allocate the routed-expert buffers; "all" covers them.
_ROUTED_EXPERT_LORA_TARGETS = frozenset({"gate_up_proj", "down_proj", "all"})


def _puzzle_moe_layer_configs(hf_config: Any) -> list:
    """The layer config each MoE block builds, in block order."""
    return [
        hf_config.get_nemotron_h_config_for_layer(layer_idx)
        for layer_idx, block in enumerate(hf_config.block_configs)
        if block["block_type"] == "moe"
    ]


def _lora_may_allocate_routed_experts(cfg: Any) -> bool:
    """Whether this launch's LoRA pool can allocate per-routed-expert buffers."""
    if cfg.enable_lora is False:
        # check_lora_server_args ignores lora_paths when LoRA is explicitly off.
        return False
    if not (cfg.enable_lora or cfg.lora_paths):
        return False
    targets = cfg.lora_target_modules
    if not targets:
        # The adapters' target modules are read after this point; assume the
        # routed experts are reachable rather than let the pool mis-size them.
        return True
    if isinstance(targets, str):
        targets = {targets}
    from sglang.srt.lora.lora_config import get_normalized_target_modules

    return bool(get_normalized_target_modules(targets) & _ROUTED_EXPERT_LORA_TARGETS)


def _validate_puzzle_modes(cfg: Any, puzzle_layout: Any) -> None:
    """Reject launch modes the Puzzle layout's per-layer expert shapes cannot serve."""
    if puzzle_layout is None:
        return
    lora = _lora_may_allocate_routed_experts(cfg)
    return_routed = cfg.enable_return_routed_experts
    per_token = cfg.expert_distribution_recorder_mode == "per_token"
    if not (lora or return_routed or per_token):
        return
    moe_layers = _puzzle_moe_layer_configs(puzzle_layout)
    if not moe_layers:
        return

    if lora:
        pool_width = puzzle_layout.moe_intermediate_size
        widths = {layer.moe_intermediate_size for layer in moe_layers}
        if widths != {pool_width}:
            raise ValueError(
                "LoRA cannot size the routed-expert buffers for this Puzzle layout: "
                "the pool sizes every layer's down-projection A from the top-level "
                f"moe_intermediate_size ({pool_width}), but the MoE layers resolve "
                f"{sorted(widths)}. Disable --enable-lora/--lora-paths, restrict "
                "--lora-target-modules to attention projections (for example "
                "qkv_proj and o_proj), or use a checkpoint whose MoE layers share "
                "the top-level width."
            )

    top_ks = {layer.num_experts_per_tok for layer in moe_layers}
    if return_routed and top_ks != {puzzle_layout.num_experts_per_tok}:
        raise ValueError(
            "--enable-return-routed-experts captures one top-k width for every layer "
            "from the top-level num_experts_per_tok "
            f"({puzzle_layout.num_experts_per_tok}), but this Puzzle layout's MoE layers "
            f"select {sorted(top_ks)} experts. Disable "
            "--enable-return-routed-experts, or set num_experts_per_tok at the top "
            "level to the value every MoE block selects."
        )

    if per_token and max(top_ks) > _PER_TOKEN_RECORDER_TOP_K_COLUMNS:
        raise ValueError(
            "--expert-distribution-recorder-mode per_token stores "
            f"{_PER_TOKEN_RECORDER_TOP_K_COLUMNS} top-k columns per token, but this "
            f"Puzzle layout's MoE layers select up to {max(top_ks)} experts. Use "
            "--expert-distribution-recorder-mode stat or stat_approx, or disable the "
            "per-token recorder."
        )
