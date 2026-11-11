# SPDX-License-Identifier: Apache-2.0
"""Server-argument resolution for the LoRA adapters."""

from __future__ import annotations

import logging
from typing import Any, List

from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    model_config_of,
    resolving_view,
    use_mla_backend,
)
from sglang.srt.arg_groups.overrides import declare_resolution, register_post_process
from sglang.srt.environ import envs
from sglang.srt.lora.lora_config import (
    get_normalized_target_modules,
    load_adapter_config,
)
from sglang.srt.lora.lora_registry import LoRARef
from sglang.srt.lora.moe.families import (
    CONFIG_QUANTIZATIONS,
    default_vendor,
    family_of_config,
)
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)


def _check_v2_lora_modes(cfg: Any, option: str):
    for unsupported, mode in (
        (cfg.attn_dp_size > 1, "DP-attention with --attn-dp-size > 1"),
        (cfg.enable_two_batch_overlap, "two-batch overlap"),
        # Both reach the legacy kv_b correction kernels with V2 batch metadata.
        (envs.SGLANG_EXPERIMENTAL_LORA_OPTI.get(), "SGLANG_EXPERIMENTAL_LORA_OPTI"),
        (get_platform().is_hip, "ROCm"),
    ):
        if unsupported:
            raise ValueError(f"{option} does not yet support {mode}")


def parse_lora_paths(lora_paths: Any) -> List[LoRARef]:
    """Normalize configured adapter paths to LoRARef records."""
    if lora_paths is None:
        return []
    if isinstance(lora_paths, dict):
        return [
            LoRARef(
                lora_id=LoRARef.deterministic_id(k, v),
                lora_name=k,
                lora_path=v,
                pinned=False,
            )
            for k, v in lora_paths.items()
        ]
    if not isinstance(lora_paths, list):
        raise ValueError(
            f"Invalid type for --lora-paths: {type(lora_paths)}. "
            "Expected a list or a dictionary."
        )
    parsed_lora_paths = []
    for lora_path in lora_paths:
        if isinstance(lora_path, str):
            if "=" in lora_path:
                name, path = lora_path.split("=", 1)
                lora_ref = LoRARef(
                    lora_id=LoRARef.deterministic_id(name, path),
                    lora_name=name,
                    lora_path=path,
                    pinned=False,
                )
            else:
                lora_ref = LoRARef(
                    lora_id=LoRARef.deterministic_id(lora_path, lora_path),
                    lora_name=lora_path,
                    lora_path=lora_path,
                    pinned=False,
                )
        elif isinstance(lora_path, dict):
            assert "lora_name" in lora_path and "lora_path" in lora_path, (
                f"When providing LoRA paths as a list of dict, each dict should contain 'lora_name' and 'lora_path' keys. Got: {lora_path}"
            )
            lora_ref = LoRARef(
                lora_id=LoRARef.deterministic_id(
                    lora_path["lora_name"], lora_path["lora_path"]
                ),
                lora_name=lora_path["lora_name"],
                lora_path=lora_path["lora_path"],
                pinned=lora_path.get("pinned", False),
            )
        else:
            raise ValueError(
                f"Invalid type for item in --lora-paths list: {type(lora_path)}. "
                "Expected a string or a dictionary."
            )
        parsed_lora_paths.append(lora_ref)
    return parsed_lora_paths


def check_lora_server_args(server_args: Any):
    cfg = resolving_view(server_args)

    assert cfg.max_device_loras > 0, "max_device_loras must be positive"

    # Enable LoRA if any LoRA paths are provided for backward compatibility.
    if cfg.lora_paths:
        if cfg.enable_lora is None:
            declare_resolution(server_args, "check_lora_server_args", enable_lora=True)
            logger.warning(
                "--enable-lora is set to True because --lora-paths is provided."
            )
        elif cfg.enable_lora is False:
            logger.warning(
                "--enable-lora is set to False, any provided lora_paths will be ignored."
            )

    if cfg.enable_lora:
        if cfg.enable_two_batch_overlap:
            # TBO children are sliced from the parent ForwardBatch without a
            # LoRA batch of their own, so the adapter segments outrun their rows.
            raise ValueError("LoRA does not support --enable-two-batch-overlap")

        if cfg.lora_backend == "triton_v2" and not cfg.moe_runner_backend.startswith(
            "lora"
        ):
            _check_v2_lora_modes(cfg, "--lora-backend triton_v2")

        if cfg.enable_lora_overlap_loading is None:
            declare_resolution(
                server_args, "check_lora_server_args", enable_lora_overlap_loading=False
            )

        if cfg.enable_lora_overlap_loading:
            # TODO (glenliu21): use some sort of buffer with eviction instead of enforcing a limit
            max_host_loras_limit = cfg.max_device_loras * 2
            assert (
                cfg.max_host_loras is not None
                and cfg.max_host_loras <= max_host_loras_limit
            ), (
                "Enabling LoRA overlap loading requires pinning LoRA adapter weights in CPU memory, "
                f"so --max-host-loras must be less than or equal to double --max-device-loras: {max_host_loras_limit}"
            )

        check_lora_speculative_compatibility(server_args)

        declare_resolution(
            server_args,
            "check_lora_server_args",
            lora_paths=parse_lora_paths(cfg.lora_paths),
        )

        # Normalize target modules to a set; keep {"all"} as a sentinel
        # that gets resolved model-awarely in lora_manager.init_lora_shapes().
        if cfg.lora_target_modules:
            declare_resolution(
                server_args,
                "check_lora_server_args",
                lora_target_modules=set(cfg.lora_target_modules),
            )
            if "all" in cfg.lora_target_modules:
                assert len(cfg.lora_target_modules) == 1, (
                    "If 'all' is specified in --lora-target-modules, it should be the only module specified."
                )

        assert cfg.lora_paths or (cfg.max_lora_rank and cfg.lora_target_modules), (
            "When no initial --lora-paths is provided, you need to specify both --max-lora-rank and --lora-target-modules for LoRA initialization."
        )

        if cfg.max_host_loras is not None:
            assert cfg.max_host_loras >= cfg.max_device_loras, (
                "max_host_loras should be greater than or equal to max_device_loras. "
                f"max_host_loras={cfg.max_host_loras}, max_device_loras={cfg.max_device_loras}"
            )
            assert len(cfg.lora_paths) <= cfg.max_host_loras, (
                "The number of LoRA paths should not exceed max_host_loras. "
                f"max_host_loras={cfg.max_host_loras}, lora_paths={len(cfg.lora_paths)}"
            )

        if cfg.max_lora_chunk_size is not None:
            assert (
                16 <= cfg.max_lora_chunk_size <= 128
                and (cfg.max_lora_chunk_size & (cfg.max_lora_chunk_size - 1)) == 0
            ), "--max-lora-chunk-size must be a power of 2 between 16 and 128."

        if cfg.lora_use_virtual_experts:
            logger.info("Virtual expert computation enabled.")

        assert cfg.lora_drain_wait_threshold >= 0.0, (
            "--lora-drain-wait-threshold must be non-negative."
        )

        check_kv_b_lora_prefix_cache(server_args)

    check_lora_moe_runner_args(server_args)


def _adapter_paths(lora_paths: Any) -> list[str]:
    if isinstance(lora_paths, dict):
        return list(lora_paths.values())
    paths = []
    for entry in lora_paths or ():
        if isinstance(entry, str):
            paths.append(entry.split("=", 1)[-1])
        elif isinstance(entry, dict):
            paths.append(entry.get("lora_path"))
        elif isinstance(entry, LoRARef):
            # Python callers (model_batch resolves without check_server_args).
            paths.append(entry.lora_path)
    return [path for path in paths if path]


def resolve_lora_targets(cfg: Any, base_hf_config=None) -> set[str]:
    """Use the server target list (including hot loads), or the preload union."""
    if cfg.lora_target_modules:
        return get_normalized_target_modules(cfg.lora_target_modules, base_hf_config)
    names = set()
    for path in _adapter_paths(cfg.lora_paths):
        # The LoRA manager reports an adapter without a target list.
        names |= get_normalized_target_modules(
            load_adapter_config(path).get("target_modules") or [], base_hf_config
        )
    return names


def _targets_routed_experts(cfg: Any) -> bool:
    names = resolve_lora_targets(cfg)
    return "all" in names or {"gate_up_proj", "down_proj"} <= names


# Text model types treated as dense regardless of expert-count fields.
_DENSE_TEXT_MODEL_TYPES = frozenset({"qwen3_5_text"})


def _has_routed_experts(model_config: Any) -> bool:
    text_config = model_config.hf_text_config
    text_model_type = getattr(text_config, "model_type", None)
    if text_model_type in _DENSE_TEXT_MODEL_TYPES:
        return False
    # Dense configs of these models still carry an expert count.
    if text_model_type in ("nemotron_h", "nemotron_h_puzzle"):
        return "moe" in text_config.layers_block_type
    if text_model_type in ("gemma4", "gemma4_text"):
        return bool(getattr(text_config, "enable_moe_block", False))
    for config in (text_config, model_config.hf_config):
        for field in (
            "num_experts",
            "num_local_experts",
            "n_routed_experts",
            "moe_num_experts",
        ):
            value = getattr(config, field, None)
            if isinstance(value, int) and value > 0:
                return True
    return False


@register_post_process
def resolve_lora_moe_runner_backend(view: Any) -> dict:
    """Pick the family's default lora_* runner for expert-targeted v2 LoRA."""
    if (
        view.moe_runner_backend != "auto"
        or view.lora_backend != "triton_v2"
        or not (view.enable_lora or (view.enable_lora is None and view.lora_paths))
    ):
        return {}
    model_config = model_config_of(view)
    if not _has_routed_experts(model_config) or not _targets_routed_experts(view):
        return {}
    family = family_of_config(model_config)
    if family is None:
        logger.info(
            "--moe-runner-backend stays auto: MoE LoRA has no base-GEMM provider "
            "for quantization %r",
            model_config.quantization,
        )
        return {}
    backend = f"lora_{default_vendor(family)}"
    logger.info(
        "--moe-runner-backend auto -> %s: --lora-backend triton_v2 serves the %s "
        "MoE experts through the LoRA runner",
        backend,
        family,
    )
    return {"moe_runner_backend": backend}


def _lora_targets_kv_b_proj(server_args: Any) -> bool:
    """Whether the CLI LoRA targets name ``kv_b_proj``.

    Adapters that only come with --lora-paths resolve their targets in
    LoRAManager.init_lora_shapes, which re-checks there.
    """
    cfg = resolving_view(server_args)
    targets = cfg.lora_target_modules
    if not targets:
        return False
    if set(targets) == {"all"}:
        return use_mla_backend(server_args)
    from sglang.srt.lora.utils import get_normalized_target_modules

    return "kv_b_proj" in get_normalized_target_modules(targets)


def check_kv_b_lora_prefix_cache(server_args: Any):
    """Keep cached prefixes off the MHA paths when an adapter targets kv_b_proj."""
    if not _lora_targets_kv_b_proj(server_args):
        return
    from sglang.srt.lora.utils import kv_b_lora_prefix_cache_error

    cfg = resolving_view(server_args)
    prefill_backend, _ = attention_backends_of(cfg)
    error = kv_b_lora_prefix_cache_error(
        prefill_backend,
        disable_chunked_prefix_cache=True,
        enable_kv_cache_sharding=cfg.enable_kv_cache_sharding,
        fa4_absorbed_mla=get_platform().is_sm100_or_sm110,
    )
    if error is not None:
        raise ValueError(error)
    if not cfg.disable_chunked_prefix_cache:
        declare_resolution(
            server_args,
            "check_kv_b_lora_prefix_cache",
            disable_chunked_prefix_cache=True,
        )
        logger.info(
            "LoRA targets kv_b_proj: chunked prefix cache disabled so cached "
            "prefixes take the absorbed MLA path, which applies the adapter."
        )


def check_lora_moe_runner_args(server_args: Any):
    """Reject unsupported LoRA MoE configurations before layer attachment."""
    cfg = resolving_view(server_args)
    if (
        cfg.speculative_algorithm is not None
        and cfg.speculative_moe_runner_backend is not None
        and cfg.speculative_moe_runner_backend.startswith("lora")
    ):
        # Draft models have no LoRA adapters.
        raise ValueError(
            f"--speculative-moe-runner-backend {cfg.speculative_moe_runner_backend} "
            "is not supported: the LoRA MoE runner serves adapter traffic on the "
            "target model"
        )
    backend = cfg.moe_runner_backend
    if not backend.startswith("lora"):
        return
    if not cfg.enable_lora:
        raise ValueError(
            f"--moe-runner-backend {backend} requires --enable-lora (or --lora-paths)"
        )
    if cfg.lora_backend != "triton_v2":
        raise ValueError(
            f"--moe-runner-backend {backend} requires --lora-backend triton_v2"
        )
    _check_v2_lora_modes(cfg, f"--moe-runner-backend {backend}")
    # The checkpoint's resolved method, not the flag (often unset or an alias).
    quantization = model_config_of(cfg).quantization
    if quantization not in CONFIG_QUANTIZATIONS:
        supported = ", ".join(q or "unquantized" for q in CONFIG_QUANTIZATIONS)
        raise ValueError(
            f"--moe-runner-backend {backend} cannot serve {quantization} MoE "
            f"weights. Checkpoint methods accepted at startup are {supported}."
        )
    if cfg.moe_a2a_backend != "none":
        raise ValueError(
            f"--moe-runner-backend {backend} requires Standard dispatch, "
            f"got --moe-a2a-backend {cfg.moe_a2a_backend}"
        )
    if cfg.ep_join_mode is not None:
        raise ValueError(
            f"--moe-runner-backend {backend} does not yet support elastic EP"
        )
    if (
        cfg.enable_eplb
        or cfg.init_expert_location != "trivial"
        or cfg.ep_num_redundant_experts > 0
    ):
        raise ValueError(
            f"--moe-runner-backend {backend} currently requires trivial expert placement "
            "without EPLB or redundant experts"
        )


def check_lora_speculative_compatibility(server_args: Any):
    """Validate LoRA + speculative decoding combinations.

    Adapters apply to the target only; a shared draft runs unadapted.
    Matches resolved algorithm names (NEXTN has collapsed to EAGLE).
    """
    cfg = resolving_view(server_args)
    if cfg.speculative_algorithm in ["NGRAM", None]:
        return

    # These algorithms present a uniform per-request token width during
    # verify, which is what the LoRA segment layout assumes.
    lora_spec_algorithms = ("EAGLE", "EAGLE3", "DFLASH", "DSPARK")
    if cfg.speculative_algorithm not in lora_spec_algorithms:
        promoted = (
            " (NEXTN/EAGLE with a Gemma4 assistant draft is automatically "
            "promoted to FROZEN_KV_MTP, which does not support LoRA)"
            if cfg.speculative_algorithm == "FROZEN_KV_MTP"
            else ""
        )
        raise ValueError(
            "LoRA is only compatible with NGRAM, EAGLE, NEXTN, EAGLE3, "
            "DFLASH, or DSPARK speculative decoding, not "
            f"{cfg.speculative_algorithm}{promoted}."
        )

    ragged_mode = envs.SGLANG_RAGGED_VERIFY_MODE.get()

    # Each entry: (is unsupported, why). Reasons are appended to a shared
    # prefix so the message names the combination, not just the flag.
    unsupported = [
        (
            cfg.speculative_algorithm == "DSPARK" and ragged_mode != "static",
            f"does not support SGLANG_RAGGED_VERIFY_MODE={ragged_mode!r}: "
            "the per-request verify lengths it schedules break the "
            "uniform-width LoRA segment layout",
        ),
        (
            cfg.speculative_adaptive,
            "does not support --speculative-adaptive: the draft is built "
            "from a static ServerArgs snapshot, and the runtime-state "
            "swap does not rebuild LoRA cuda-graph metadata",
        ),
        (
            "experimental_sgl_trtllm"
            in (cfg.moe_runner_backend, cfg.speculative_moe_runner_backend),
            "does not support the experimental_sgl_trtllm MoE runner: its "
            "TopK reads the LoRA config per forward, which the draft "
            "resolves against the target's after its own publish ended",
        ),
        (
            envs.SGLANG_ENABLE_OVERLAP_PLAN_STREAM.get(),
            "does not support SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1: LoRA "
            "batch preparation would run on the plan stream, unordered "
            "against in-flight forwards",
        ),
    ]
    for is_unsupported, reason in unsupported:
        if is_unsupported:
            raise ValueError(
                f"LoRA with EAGLE/NEXTN/EAGLE3 speculative decoding {reason}."
            )
