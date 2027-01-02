"""Config-time override declarations for muse_glimmer."""

import importlib.util
import json
import logging
import os
from typing import Any

import torch

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    is_attention_backend_not_set,
    model_config_of,
    resolving_view,
)
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)

_UNQUANTIZED_KV_DTYPES = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}


def _has_fa4_runtime_deps() -> bool:
    cutlass_spec = importlib.util.find_spec("cutlass")
    if cutlass_spec is None or not cutlass_spec.submodule_search_locations:
        return False
    has_cute = any(
        os.path.isdir(os.path.join(loc, "cute"))
        or os.path.isfile(os.path.join(loc, "cute.py"))
        for loc in cutlass_spec.submodule_search_locations
    )
    return has_cute and importlib.util.find_spec("quack") is not None


def _uses_page_tree_spec(cfg: Any) -> bool:
    if (cfg.page_size or 1) <= 1 or cfg.speculative_algorithm is None:
        return False
    spec_algo = cfg.speculative_algorithm.upper()
    if spec_algo == "NGRAM":
        return (cfg.speculative_ngram_max_bfs_breadth or 0) > 1
    if (cfg.speculative_eagle_topk or 0) > 1:
        return True
    return spec_algo != "DFLASH" and cfg.speculative_eagle_topk is None


def _quant_dict_has_kv_cache_quant(quant: dict) -> bool:
    for scope in (quant, quant.get("quantization")):
        if scope is None:
            continue
        algo = scope.get("kv_cache_quant_algo")
        if algo and str(algo).lower() != "auto":
            return True
        if scope.get("kv_cache_scheme"):
            return True
    return False


def _checkpoint_has_kv_cache_quant(
    hf_config: Any, model_path: str, revision: str | None
) -> bool:
    from sglang.srt.hf_transformers import download_from_hf
    from sglang.srt.model_loader.checkpoint_quantization import (
        resolve_checkpoint_quant_spec,
    )

    spec = resolve_checkpoint_quant_spec(hf_config)
    if spec is not None and _quant_dict_has_kv_cache_quant(spec.config):
        return True

    folder = download_from_hf(
        model_path, allow_patterns=["*hf_quant_config.json"], revision=revision
    )
    with os.scandir(folder) as entries:
        sidecars = [
            entry.path
            for entry in entries
            if entry.name.endswith("hf_quant_config.json") and entry.is_file()
        ]
    if not sidecars:
        return False
    if len(sidecars) > 1:
        raise ValueError(f"Found multiple ModelOpt quantization configs: {sidecars}")
    with open(sidecars[0], encoding="utf-8") as f:
        return _quant_dict_has_kv_cache_quant(json.load(f))


def _kv_dtype_matches_compute(
    kv_dtype: str | None,
    compute_dtype: torch.dtype,
    *,
    hf_config: Any,
    model_path: str,
    revision: str | None,
) -> bool:
    if compute_dtype not in (torch.bfloat16, torch.float16):
        return False
    if kv_dtype in (None, "auto"):
        return not _checkpoint_has_kv_cache_quant(hf_config, model_path, revision)
    return _UNQUANTIZED_KV_DTYPES.get(kv_dtype) == compute_dtype


@_register_for("MuseGlimmerForConditionalGeneration", "MuseGlimmerForCausalLM")
def _muse_glimmer_sm12x_overrides(server_args: Any, hf_config: Any) -> dict:
    platform = get_platform()
    if not platform.is_sm120:
        return {}
    cfg = resolving_view(server_args)
    if platform.device_sm not in (120, 121):
        if cfg.fp4_gemm_runner_backend == "auto":
            return {"fp4_gemm_runner_backend": "marlin"}
        return {}
    if cfg.enable_deterministic_inference or cfg.rl_on_policy_target is not None:
        return {}

    overrides: dict[str, Any] = {}
    if cfg.enable_fused_qk_norm_rope is None:
        overrides["enable_fused_qk_norm_rope"] = True

    if (
        not is_attention_backend_not_set(cfg)
        or cfg.enable_mis
        or (cfg.speculative_algorithm or "").upper() == "DSPARK"
        or _uses_page_tree_spec(cfg)
        or not _has_fa4_runtime_deps()
    ):
        return overrides

    compute_dtype = model_config_of(server_args).dtype
    if not _kv_dtype_matches_compute(
        cfg.kv_cache_dtype,
        compute_dtype,
        hf_config=hf_config,
        model_path=cfg.model_path,
        revision=cfg.revision,
    ):
        return overrides

    if cfg.speculative_draft_attention_backend in (None, "fa4"):
        if cfg.speculative_draft_model_path is not None:
            from sglang.srt.arg_groups.speculative_hook import _load_draft_hf_config
            from sglang.srt.configs.model_config import _get_and_verify_dtype
            from sglang.srt.hf_transformers import get_hf_text_config

            draft_hf_config = _load_draft_hf_config(cfg)
            if draft_hf_config is None:
                return overrides
            draft_dtype = _get_and_verify_dtype(
                get_hf_text_config(draft_hf_config), cfg.dtype
            )
            if not _kv_dtype_matches_compute(
                cfg.speculative_draft_kv_cache_dtype or cfg.kv_cache_dtype,
                draft_dtype,
                hf_config=draft_hf_config,
                model_path=cfg.speculative_draft_model_path,
                revision=cfg.speculative_draft_model_revision,
            ):
                return overrides
        elif cfg.speculative_draft_kv_cache_dtype is not None:
            if not _kv_dtype_matches_compute(
                cfg.speculative_draft_kv_cache_dtype,
                compute_dtype,
                hf_config=hf_config,
                model_path=cfg.model_path,
                revision=cfg.revision,
            ):
                return overrides

    logger.info(
        "Use fa4 as the attention backend on SM%d for Muse Glimmer", platform.device_sm
    )
    overrides["attention_backend"] = "fa4"
    return overrides
