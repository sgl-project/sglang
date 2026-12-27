"""Config-time override declarations for muse_glimmer."""

import importlib.util
import json
import logging
import os
from typing import Any, Optional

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


def _quant_dict_has_kv_cache_quant(quant: Any) -> bool:
    if not isinstance(quant, dict):
        return False
    for scope in (quant, quant.get("quantization")):
        if not isinstance(scope, dict):
            continue
        algo = scope.get("kv_cache_quant_algo")
        if algo and str(algo).lower() != "auto":
            return True
        if scope.get("kv_cache_scheme"):
            return True
    return False


def _checkpoint_may_have_kv_cache_quant(
    hf_config: Any,
    model_path: Optional[str],
) -> bool:
    if hf_config is not None:
        from sglang.srt.model_loader.checkpoint_quantization import (
            resolve_checkpoint_quant_spec,
        )

        spec = resolve_checkpoint_quant_spec(hf_config)
        if spec is not None and _quant_dict_has_kv_cache_quant(spec.config):
            return True
    if not model_path or not os.path.isdir(model_path):
        return True
    try:
        sidecars = [
            os.path.join(model_path, name)
            for name in sorted(os.listdir(model_path))
            if name.endswith("hf_quant_config.json")
            and os.path.isfile(os.path.join(model_path, name))
        ]
    except OSError:
        return True
    if not sidecars:
        return False
    if len(sidecars) > 1:
        return True
    try:
        with open(sidecars[0], encoding="utf-8") as f:
            return _quant_dict_has_kv_cache_quant(json.load(f))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return True


def _kv_dtype_matches_compute(
    kv_dtype: Optional[str],
    compute_dtype: torch.dtype,
    *,
    may_have_checkpoint_kv_quant: bool,
) -> bool:
    if compute_dtype not in (torch.bfloat16, torch.float16):
        return False
    if kv_dtype in (None, "auto"):
        return not may_have_checkpoint_kv_quant
    return _UNQUANTIZED_KV_DTYPES.get(kv_dtype) == compute_dtype


@_register_for("MuseGlimmerForConditionalGeneration", "MuseGlimmerForCausalLM")
def _muse_glimmer_sm120_overrides(server_args: Any, hf_config: Any) -> dict:
    if not get_platform().is_sm120:
        return {}
    cfg = resolving_view(server_args)
    if cfg.enable_deterministic_inference or cfg.rl_on_policy_target is not None:
        return {}

    overrides: dict[str, Any] = {}
    if cfg.enable_fused_qk_norm_rope is None:
        overrides["enable_fused_qk_norm_rope"] = True

    if (
        is_attention_backend_not_set(cfg)
        and not cfg.enable_mis
        and (cfg.speculative_algorithm or "").upper() != "DSPARK"
        and not _uses_page_tree_spec(cfg)
        and _has_fa4_runtime_deps()
    ):
        compute_dtype = model_config_of(server_args).dtype
        target_kv_ok = _kv_dtype_matches_compute(
            cfg.kv_cache_dtype,
            compute_dtype,
            may_have_checkpoint_kv_quant=(
                cfg.kv_cache_dtype == "auto"
                and _checkpoint_may_have_kv_cache_quant(hf_config, cfg.model_path)
            ),
        )
        draft_kv_ok = True
        if (
            target_kv_ok
            and cfg.speculative_draft_attention_backend in (None, "fa4")
            and (
                cfg.speculative_draft_kv_cache_dtype is not None
                or cfg.speculative_draft_model_path is not None
            )
        ):
            effective_draft_kv = (
                cfg.speculative_draft_kv_cache_dtype or cfg.kv_cache_dtype
            )
            if cfg.speculative_draft_model_path is not None:
                from sglang.srt.arg_groups.speculative_hook import (
                    _load_draft_hf_config,
                )
                from sglang.srt.configs.model_config import _get_and_verify_dtype

                draft_hf_config = _load_draft_hf_config(cfg)
                if draft_hf_config is None:
                    draft_kv_ok = False
                else:
                    draft_text_config = (
                        getattr(draft_hf_config, "text_config", None) or draft_hf_config
                    )
                    draft_compute_dtype = _get_and_verify_dtype(
                        draft_text_config, cfg.dtype
                    )
                    draft_may_have_kv_quant = (
                        effective_draft_kv == "auto"
                        and _checkpoint_may_have_kv_cache_quant(
                            draft_hf_config,
                            cfg.speculative_draft_model_path,
                        )
                    )
                    draft_kv_ok = _kv_dtype_matches_compute(
                        effective_draft_kv,
                        draft_compute_dtype,
                        may_have_checkpoint_kv_quant=draft_may_have_kv_quant,
                    )
            else:
                draft_kv_ok = _kv_dtype_matches_compute(
                    effective_draft_kv,
                    compute_dtype,
                    may_have_checkpoint_kv_quant=False,
                )
        if target_kv_ok and draft_kv_ok:
            logger.info("Use fa4 as the attention backend on SM12x for Muse Glimmer")
            overrides["attention_backend"] = "fa4"
    return overrides
