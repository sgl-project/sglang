"""Registry and read views shared by model override providers.

Model-family modules in ``model_overrides/`` import this module without
creating a dependency back to ``overrides.py``.
"""

import logging
from collections.abc import Collection
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import msgspec

import sglang.srt.platforms as _platforms
from sglang.srt.platforms.interface import (
    AttentionBackendRequest,
    AttentionPhase,
    require_out_of_tree_impl,
)
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import is_mps

logger = logging.getLogger(__name__)

_UNSET_PLATFORM = object()
# Kept as a module attribute so tests patching
# ``model_override_base.current_platform`` continue to intercept lookups; when
# unpatched, lookups resolve ``sglang.srt.platforms.current_platform``
# dynamically so patches on ``sglang.srt.platforms`` also take effect.
current_platform: Any = _UNSET_PLATFORM


def _active_platform() -> Any:
    if current_platform is not _UNSET_PLATFORM:
        return current_platform
    return _platforms.current_platform


# Constant per-architecture overrides.
MODEL_OVERRIDES: Dict[str, Dict[str, Any]] = {
    # These models require bfloat16 regardless of the requested dtype.
    "MistralLarge3ForCausalLM": {"dtype": "bfloat16"},
    "MistralLarge4ForCausalLM": {"dtype": "bfloat16"},
    "PixtralForConditionalGeneration": {"dtype": "bfloat16"},
}


# Derived per-architecture override providers, in registration order.
_MODEL_OVERRIDE_FNS: Dict[str, List[Callable[..., dict]]] = {}


# Predicate-keyed providers, in registration order.
_PREDICATE_OVERRIDE_FNS: List[Tuple[Callable[[str], bool], Callable[..., dict]]] = []


def register_model_override(architecture: str):
    """Register a derived-override provider for ``architecture``.

    The decorated callable receives ``(server_args, hf_config)``, must not
    mutate either, and returns a ``{field: resolved_value}`` dict (possibly
    empty when nothing applies). Providers needing derived model data beyond
    the HF config go through ``model_config_of(server_args)`` (cached,
    read-only) — never anything mutating.
    """

    def decorator(fn: Callable[..., dict]) -> Callable[..., dict]:
        _MODEL_OVERRIDE_FNS.setdefault(architecture, []).append(fn)
        return fn

    return decorator


def register_model_override_predicate(predicate: Callable[[str], bool]):
    """Register a derived-override provider keyed by an architecture
    predicate. Same callable contract as ``register_model_override``."""

    def decorator(fn: Callable[..., dict]) -> Callable[..., dict]:
        _PREDICATE_OVERRIDE_FNS.append((predicate, fn))
        return fn

    return decorator


# --moe-a2a-backend values DSpark with DP attention is validated on, per
# architecture that differs from the default.
DSPARK_DP_A2A_BACKENDS_DEFAULT: Tuple[str, ...] = ("none", "megamoe", "mori")
_DSPARK_DP_A2A_BACKENDS: Dict[str, Tuple[str, ...]] = {}


def register_dspark_dp_a2a_backends(
    architecture: str, backends: Tuple[str, ...]
) -> None:
    _DSPARK_DP_A2A_BACKENDS[architecture] = backends


def dspark_dp_a2a_backends(architecture: str) -> Tuple[str, ...]:
    return _DSPARK_DP_A2A_BACKENDS.get(architecture, DSPARK_DP_A2A_BACKENDS_DEFAULT)


def _invoke_provider(
    fn: Callable[..., dict], server_args: Any, hf_config: Any
) -> Dict[str, Any]:
    declared = fn(server_args, hf_config)
    if not isinstance(declared, dict):
        raise TypeError(
            f"model override provider {fn.__qualname__} must return a dict, "
            f"got {type(declared).__name__}"
        )
    return declared


class ResolvedView:
    """Read-only snapshot of declarations over raw inputs, used by post-process passes."""

    __slots__ = ("_server_args", "_overlay")

    def __init__(self, server_args: Any, overlay: Optional[Dict[str, Any]] = None):
        object.__setattr__(self, "_server_args", server_args)
        object.__setattr__(self, "_overlay", overlay or {})

    def __getattr__(self, name: str) -> Any:
        overlay = object.__getattribute__(self, "_overlay")
        if name in overlay:
            return overlay[name]
        return getattr(object.__getattribute__(self, "_server_args"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(
            "ResolvedView is read-only; post-process passes return declarations"
        )


class ResolvingConfig:
    """Live view of declarations over raw inputs.

    Unlike ``ResolvedView``, each read observes declarations made since construction.
    """

    __slots__ = ("_server_args",)

    def __init__(self, server_args: Any):
        object.__setattr__(self, "_server_args", server_args)

    def __getattr__(self, name: str) -> Any:
        server_args = object.__getattribute__(self, "_server_args")
        for _source, declared in reversed(
            getattr(server_args, "_resolved_overrides", None) or ()
        ):
            if name in declared:
                return declared[name]
        return getattr(server_args, name)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(
            "ResolvingConfig is read-only; resolution writes through declarations"
        )


def resolving_view(server_args: Any) -> ResolvingConfig:
    """A live read view of what resolution has decided so far."""
    return ResolvingConfig(server_args)


def _declaration_overlay(server_args: Any) -> Dict[str, Any]:
    """Merge declarations in order, with the last writer winning."""
    overlay: Dict[str, Any] = {}
    for _source, declared in getattr(server_args, "_resolved_overrides", None) or ():
        overlay.update(declared)
    return overlay


def resolved_view(server_args: Any) -> ResolvedView:
    """Snapshot current declarations over the record fields in a read-only view."""
    return ResolvedView(server_args, overlay=_declaration_overlay(server_args))


def attention_backends_of(cfg: Any) -> tuple:
    """(prefill, decode) attention backends of a config-shaped object (a
    ResolvedView mid-resolution, or pristine server_args at dispatch time):
    split fields fall back to the base backend."""
    prefill = (
        cfg.prefill_attention_backend
        if cfg.prefill_attention_backend
        else cfg.attention_backend
    )
    decode = (
        cfg.decode_attention_backend
        if cfg.decode_attention_backend
        else cfg.attention_backend
    )
    return prefill, decode


def _register_for(*architectures: str):
    """Register one provider for several architectures (family lists)."""

    def decorator(fn: Callable[..., dict]) -> Callable[..., dict]:
        for architecture in architectures:
            register_model_override(architecture)(fn)
        return fn

    return decorator


def record_of(view: Any) -> Any:
    """The record a view reads through.

    For the few helpers a view cannot serve: `get_default_attn_backend` reads
    through *both* overlays, so it needs the record the two views are built
    from rather than either one of them.
    """
    return object.__getattribute__(view, "_server_args")


def is_attention_backend_not_set(cfg: Any):
    """Return whether all three attention backends are unset in the resolving view."""
    return (
        cfg.attention_backend is None
        and cfg.prefill_attention_backend is None
        and cfg.decode_attention_backend is None
    )


def use_mla_backend(server_args: Any):
    from sglang.srt.configs.model_config import AttentionArch

    model_config = model_config_of(server_args)
    return model_config.attention_arch == AttentionArch.MLA


def model_config_of(server_args: Any):
    """Build and memoize ModelConfig on the underlying record, accepting records or views."""
    if isinstance(server_args, (ResolvedView, ResolvingConfig)):
        server_args = record_of(server_args)
    # Lazy init to avoid circular import
    cfg = resolving_view(server_args)
    from sglang.srt.configs.model_config import ModelConfig

    memo = getattr(server_args, "_model_config", None)
    built_from = getattr(server_args, "_model_config_built_from", None)
    if memo is not None and built_from is None:
        # A configuration a fixture supplied carries no key and is handed
        # back as it is.
        return memo
    # The key is the path this record carried when the cache was filled.
    # The GGUF and ModelScope handlers declare a different `model_path`, and
    # a configuration built before them describes another checkpoint.
    # `ModelConfig` re-points its own `model_path` at the local pull
    # directory when the weights sit behind an object-store URI, so its
    # field is not the key. An override that turns the SWA pool off changes
    # `is_hybrid_swa`, so that flag is part of the key too.
    key = (cfg.model_path, cfg.disable_hybrid_swa_memory)
    if memo is not None and built_from == key:
        return memo

    model_config = ModelConfig.from_server_args(server_args)
    server_args._model_config = model_config
    server_args._model_config_built_from = key
    if model_config.is_hybrid_swa:
        logger.info(
            "Hybrid SWA model detected. architectures=%s",
            model_config.hf_config.architectures,
        )
    return model_config


def ep_joiner_of(cfg: Any) -> bool:
    """Return whether this process was launched as an elastic-EP joiner."""
    return cfg.ep_join_mode in ("scale", "recover")


def reject_dp_size_under_context_parallel(cfg: Any, layout: str) -> None:
    """Reject `--dp-size > 1` under a DeepSeek context-parallel layout;
    attention DP there is `--attn-dp-size`."""
    if cfg.dp_size > 1:
        raise ValueError(
            f"--dp-size {cfg.dp_size} as attention data parallelism under "
            f"{layout} was removed in SGLang 1.0; use --attn-dp-size "
            f"{cfg.dp_size}."
        )


def ep_scale_joiner_of(cfg: Any) -> bool:
    """The scale-up arm of :func:`ep_joiner_of`."""
    return cfg.ep_join_mode == "scale"


def ep_offset_joiner_of(cfg: Any) -> bool:
    """Joiner taking a specific global rank: scale, or recover into a retired slot."""
    return cfg.ep_join_mode == "scale" or (
        cfg.ep_join_mode == "recover" and cfg.ep_join_rank_offset > 0
    )


def startup_weight_load_overlap_of(cfg: Any) -> bool:
    """Whether weight loading overlaps startup."""
    return cfg.startup_weight_load_mode == "overlap"


def launches_before_result_of(cfg: Any) -> bool:
    """`launches_before_result`: the overlap loop only (the scheduler picks the
    PP loop first). MLX's overlap loop also launches before the result, but no
    reader handles it, so the fact stays False there."""
    from sglang.srt.hardware_backend.mlx.runtime import use_mlx

    return cfg.pp_size == 1 and not cfg.disable_overlap_schedule and not use_mlx()


def runs_ahead_of_forwards_of(cfg: Any) -> bool:
    """`runs_ahead_of_forwards`: the torch overlap and PP loops. MLX's overlap
    loop is not covered, as for `launches_before_result`."""
    return cfg.pp_size > 1 or launches_before_result_of(cfg)


def decode_state_free_radix_of(cfg: Any) -> bool:
    """Whether a PD decode radix tree keeps FULL KV only; hybrid-SSM models only."""
    from sglang.srt.environ import envs

    # Partial configs (e.g. golden tests) carry no PD fields.
    if not (
        getattr(cfg, "disaggregation_mode", None) == "decode"
        and bool(cfg.disaggregation_decode_enable_radix_cache)
        and cfg.disable_radix_cache is False
    ):
        return False
    forced = envs.SGLANG_DECODE_STATE_FREE_RADIX.get()
    return cfg.decode_state_free_radix_default if forced is None else forced


def mamba_extra_buffer_of(cfg: Any) -> bool:
    """Return whether the resolved Mamba cache strategy requires an extra buffer."""
    if decode_state_free_radix_of(cfg):
        return False
    return cfg.disable_radix_cache is False and cfg.mamba_radix_cache_strategy in (
        "extra_buffer",
        "extra_buffer_lazy",
    )


def mamba_decode_tracking_of(cfg: Any) -> bool:
    if cfg.disable_mamba_decode_tracking:
        if cfg.speculative_algorithm is not None:
            raise ValueError(
                "Disabling Mamba decode tracking does not support speculative decoding"
            )
        return False
    return mamba_extra_buffer_of(cfg)


def _forces_eagle_topk_one(speculative_algorithm: str) -> bool:
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    # DFLASH's topk is declared by _handle_dflash, which runs after this default,
    # so it still reads None here. Matched by name, not from_string, so an
    # unregistered algorithm keeps failing in validation rather than here.
    return str(speculative_algorithm).upper() == SpeculativeAlgorithm.DFLASH.name


# Head dims (qk == vo) that trtllm-gen ships paged-KV kernels for on SM100/SM103,
# in both phases. Context also has 80; decode does not. flashinfer-ai/flashinfer#9900.
_TRTLLM_GEN_MHA_HEAD_DIMS = (64, 128, 256, 512)


def _attn_head_dim_pairs(model_config) -> tuple:
    return (
        (model_config.head_dim, model_config.v_head_dim),
        (model_config.swa_head_dim, model_config.swa_v_head_dim),
    )


def trtllm_gen_mha_serves_head_dims(model_config) -> bool:
    """Whether trtllm-gen has SM100 paged MHA kernels for the model's head dims.

    A missing kernel only surfaces at CUDA-graph capture or the first request
    ("Missing TRTLLM-GEN kernel"), and FlashInfer exposes no query for it.
    """
    return all(
        qk == vo and qk in _TRTLLM_GEN_MHA_HEAD_DIMS
        for qk, vo in _attn_head_dim_pairs(model_config)
    )


def fa4_sm100_serves_head_dims(model_config) -> bool:
    """Mirrors the SM100 rule in flash_attn/cute/interface.py:_validate_head_dims
    for 16-bit K/V: 8..128 in steps of 8, or the (192, 128) and (256, 256) kernels.
    """
    return all(
        (8 <= qk <= 128 and 8 <= vo <= 128 and qk % 8 == 0 and vo % 8 == 0)
        or (qk, vo) in ((192, 128), (256, 256))
        for qk, vo in _attn_head_dim_pairs(model_config)
    )


def _sm100_mha_backend(model_config) -> str:
    # trtllm_mha requires equal K/V row widths; fa4 carries v_head_dim through.
    if model_config.has_asymmetric_kv:
        return "fa4"
    if trtllm_gen_mha_serves_head_dims(model_config):
        return "trtllm_mha"
    backend = "fa4" if fa4_sm100_serves_head_dims(model_config) else "triton"
    missing = sorted(
        {
            (qk, vo)
            for qk, vo in _attn_head_dim_pairs(model_config)
            if not (qk == vo and qk in _TRTLLM_GEN_MHA_HEAD_DIMS)
        }
    )
    logger.info(
        "trtllm-gen has no SM100 MHA kernels for (head_dim, v_head_dim) %s; using %s.",
        ", ".join(map(str, missing)),
        backend,
    )
    return backend


def flashinfer_fa2_serves_head_dims(model_config) -> bool:
    """Whether FlashInfer's FA2 prefill handles every (qk, vo) head-dim pair.

    FA2 needs both dims to be multiples of 64, and a vo dim above 256 to be a
    multiple of 256. Other dims read out of bounds or return wrong results, and
    FlashInfer 0.7.5 rejects them in plan() (flashinfer-ai/flashinfer#4312).
    """
    return all(
        qk % 64 == 0 and vo % 64 == 0 and (vo <= 256 or vo % 256 == 0)
        for qk, vo in _attn_head_dim_pairs(model_config)
    )


_BUILTIN_HYBRID_LINEAR_ARCHS = frozenset(
    {
        "BailingMoeV2LinearForCausalLM",
        "BailingMoeV3ForCausalLM",
        "FalconH1ForCausalLM",
        "FalconMambaForCausalLM",
        "Glm5NextForConditionalGeneration",
        "InklingForConditionalGeneration",
        "Inkling2ForConditionalGeneration",
        "InternS2PreviewForConditionalGeneration",
        "JetNemotronForCausalLM",
        "JetVLMForConditionalGeneration",
        "KimiK3ForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
        "KimiLinearForCausalLM",
        "Lfm2ForCausalLM",
        "Lfm2MoeForCausalLM",
        "Lfm2VlForConditionalGeneration",
        "MambaForCausalLM",
        "Mamba2ForCausalLM",
        "MiniCPMSALAForCausalLM",
        "NemotronHForCausalLM",
        "NemotronH_Nano_VL_V2",
        "Qwen3NextForCausalLM",
        "Qwen3_5ForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
        "ZayaForCausalLM",
    }
)

_SINK_FALLBACK_ARCHS = frozenset(
    {
        "FlintForCausalLM",
        "GptOssForCausalLM",
        "GraniteMoeSWAForCausalLM",
        "GraniteSWAForCausalLM",
        "IQuestQ1ForCausalLM",
        "IQuestQ1MTP",
    }
)


def is_out_of_tree_platform() -> bool:
    """Whether the active SRT platform is an out-of-tree plugin."""
    return _active_platform().is_out_of_tree()


def active_platform_device_name() -> str:
    """Short device name of the active SRT platform."""
    return getattr(_active_platform(), "device_name", "unknown")


def _safe_cfg_getattr(obj: Any, name: str, default: Any = None) -> Any:
    """Read an optional config attribute safely.

    Heterogeneous HF configs (e.g. ``Gemma4TextConfig`` in Transformers v5)
    raise ``AmbiguousGlobalPerLayerAttributeError`` (a ``RuntimeError``) when
    accessing a per-layer attribute like ``head_dim`` globally.
    """
    if obj is None:
        return default
    try:
        return getattr(obj, name, default)
    except (AttributeError, RuntimeError):
        return default


def _extract_text_config(hf_config: Any) -> Any:
    if hf_config is None:
        return None
    get_text_config = _safe_cfg_getattr(hf_config, "get_text_config", None)
    if callable(get_text_config):
        try:
            text_cfg = get_text_config()
            if text_cfg is not None:
                return text_cfg
        except Exception:
            pass
    return _safe_cfg_getattr(hf_config, "text_config", None) or hf_config


def _is_positive_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _config_has_sliding_window(obj: Any) -> bool:
    if obj is None:
        return False
    if _is_positive_number(_safe_cfg_getattr(obj, "sliding_window_size", None)):
        return True
    if _safe_cfg_getattr(
        obj, "use_sliding_window", True
    ) is not False and _is_positive_number(
        _safe_cfg_getattr(obj, "sliding_window", None)
    ):
        return True
    pattern = _safe_cfg_getattr(obj, "sliding_window_pattern", None)
    if isinstance(pattern, str):
        return bool(pattern.strip())
    return bool(pattern)


def _detect_hybrid_linear(
    hf_config: Any,
    text_cfg: Any,
    model_config: Any,
    model_arch: Optional[str],
) -> bool:
    if model_arch in _BUILTIN_HYBRID_LINEAR_ARCHS:
        return True
    if model_arch == "GraniteMoeHybridForCausalLM":
        for cfg_obj in (hf_config, text_cfg):
            layer_types = _safe_cfg_getattr(cfg_obj, "layer_types", None)
            if layer_types and "mamba" in layer_types:
                return True
    if hf_config is not None:
        from sglang.srt.configs.model_config import uses_kda_attention

        if uses_kda_attention(hf_config):
            return True
        if model_arch is not None:
            from sglang.srt.configs.linear_attn_model_registry import (
                get_linear_attn_spec,
            )

            try:
                if get_linear_attn_spec(hf_config) is not None:
                    return True
            except AttributeError:
                # Minimal SimpleNamespace test configs may omit get_text_config().
                pass
    if (
        model_config is not None
        and getattr(model_config, "hf_config", None) is not None
    ):
        if callable(getattr(model_config.hf_config, "get_text_config", None)):
            from sglang.srt.configs.hybrid_arch import mambaish_config

            try:
                if mambaish_config(model_config) is not None:
                    return True
            except Exception:
                pass
    return False


def build_attention_backend_request(
    server_args: Any,
    hf_config: Any = None,
    *,
    model_config: Any = None,
    is_mla: Optional[bool] = None,
    phase: AttentionPhase = "both",
    has_sliding_window: Optional[bool] = None,
    has_attention_sinks: Optional[bool] = None,
    is_dsa: Optional[bool] = None,
    is_dsv4: Optional[bool] = None,
    is_hybrid_linear: Optional[bool] = None,
    is_diffusion: bool = False,
    is_deterministic: Optional[bool] = None,
) -> AttentionBackendRequest:
    """Build an ``AttentionBackendRequest`` without triggering model config I/O."""
    is_view = isinstance(server_args, (ResolvedView, ResolvingConfig))
    cfg = server_args if is_view else resolving_view(server_args)
    raw = record_of(server_args) if is_view else server_args

    if model_config is None:
        model_config = getattr(raw, "_model_config", None)
    if hf_config is None and model_config is not None:
        hf_config = getattr(model_config, "hf_config", None)

    archs = getattr(hf_config, "architectures", None) if hf_config is not None else None
    model_arch = archs[0] if archs else None

    raw_attn_arch = (
        getattr(model_config, "attention_arch", None)
        if model_config is not None
        else None
    )
    if raw_attn_arch is None:
        attention_arch = None
    elif hasattr(raw_attn_arch, "name"):
        attention_arch = raw_attn_arch.name
    else:
        attention_arch = str(raw_attn_arch)

    resolved_is_mla = bool(is_mla) if is_mla is not None else attention_arch == "MLA"

    if is_dsa is None or is_dsv4 is None:
        from sglang.srt.configs.model_config import is_deepseek_dsa, is_deepseek_v4

        resolved_is_dsa = (
            bool(is_dsa)
            if is_dsa is not None
            else (hf_config is not None and is_deepseek_dsa(hf_config))
        )
        resolved_is_dsv4 = (
            bool(is_dsv4)
            if is_dsv4 is not None
            else (hf_config is not None and is_deepseek_v4(hf_config))
        )
    else:
        resolved_is_dsa = bool(is_dsa)
        resolved_is_dsv4 = bool(is_dsv4)

    text_cfg = _extract_text_config(hf_config)
    if is_hybrid_linear is None:
        resolved_is_hybrid_linear = _detect_hybrid_linear(
            hf_config, text_cfg, model_config, model_arch
        )
    else:
        resolved_is_hybrid_linear = bool(is_hybrid_linear)

    if has_sliding_window is None:
        mc_swa_size = (
            getattr(model_config, "sliding_window_size", None)
            if model_config is not None
            else None
        )
        resolved_swa = bool(
            (
                model_config is not None
                and (
                    getattr(model_config, "is_hybrid_swa", False)
                    or _is_positive_number(mc_swa_size)
                )
            )
            or _config_has_sliding_window(hf_config)
            or _config_has_sliding_window(text_cfg)
        )
    else:
        resolved_swa = bool(has_sliding_window)

    if has_attention_sinks is None:
        sink_attrs = (
            "learnable_sink",
            "add_swa_attention_sink_bias",
            "add_full_attention_sink_bias",
        )
        resolved_sinks = bool(
            (
                model_config is not None
                and getattr(model_config, "has_attention_sinks", False)
            )
            or (
                hf_config is not None
                and any(
                    bool(_safe_cfg_getattr(obj, attr, False))
                    for obj in (hf_config, text_cfg)
                    if obj is not None
                    for attr in sink_attrs
                )
            )
            or (model_config is None and model_arch in _SINK_FALLBACK_ARCHS)
        )
    else:
        resolved_sinks = bool(has_attention_sinks)

    head_dim = (
        getattr(model_config, "head_dim", None) if model_config is not None else None
    )
    if head_dim is None and text_cfg is not None:
        head_dim = _safe_cfg_getattr(text_cfg, "head_dim", None)
    v_head_dim = (
        getattr(model_config, "v_head_dim", None) if model_config is not None else None
    )
    if v_head_dim is None and text_cfg is not None:
        v_head_dim = _safe_cfg_getattr(text_cfg, "v_head_dim", None)
    swa_head_dim = (
        getattr(model_config, "swa_head_dim", None)
        if model_config is not None
        else None
    )
    swa_v_head_dim = (
        getattr(model_config, "swa_v_head_dim", None)
        if model_config is not None
        else None
    )

    kv_cache_dtype = getattr(cfg, "kv_cache_dtype", None) or "auto"
    is_speculative = getattr(cfg, "speculative_algorithm", None) is not None
    resolved_deterministic = (
        bool(is_deterministic)
        if is_deterministic is not None
        else bool(
            getattr(cfg, "enable_deterministic_inference", False)
            or getattr(cfg, "rl_on_policy_target", None) is not None
        )
    )

    return AttentionBackendRequest(
        model_arch=model_arch,
        attention_arch=attention_arch,
        phase=phase,
        has_sliding_window=resolved_swa,
        has_attention_sinks=resolved_sinks,
        is_mla=resolved_is_mla,
        is_dsa=resolved_is_dsa,
        is_dsv4=resolved_is_dsv4,
        is_hybrid_linear=resolved_is_hybrid_linear,
        is_diffusion=is_diffusion,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        swa_head_dim=swa_head_dim,
        swa_v_head_dim=swa_v_head_dim,
        kv_cache_dtype=kv_cache_dtype,
        is_speculative=is_speculative,
        is_deterministic=resolved_deterministic,
    )


def resolve_platform_attention_backend(
    request: AttentionBackendRequest,
) -> Optional[str]:
    """Ask the active platform for the default attention backend for ``request``."""
    return _active_platform().resolve_attention_backend(request)


def resolve_platform_attention_overrides(
    server_args: Any,
    hf_config: Any = None,
    *,
    model_config: Any = None,
    is_mla: Optional[bool] = None,
    has_sliding_window: Optional[bool] = None,
    has_attention_sinks: Optional[bool] = None,
    is_dsa: Optional[bool] = None,
    is_dsv4: Optional[bool] = None,
    is_hybrid_linear: Optional[bool] = None,
    is_diffusion: bool = False,
    is_deterministic: Optional[bool] = None,
) -> Dict[str, str]:
    """Resolve unified or per-phase attention overrides from the active platform.

    Respects backends already specified on ``server_args``:
    - If ``attention_backend`` or both ``prefill_attention_backend`` and
      ``decode_attention_backend`` are already set, returns ``{}``.
    - If only one phase is already set, queries the platform for the remaining
      unset phase (falling back to ``phase="both"`` if that returns ``None``)
      without overwriting the explicit phase.
    - If no backend is set, first queries ``phase="both"``; when that returns
      ``None`` on an out-of-tree platform, queries ``"prefill"`` and
      ``"decode"`` independently and keeps whichever phase(s) the platform
      resolves.
    """
    cfg = (
        server_args
        if isinstance(server_args, (ResolvedView, ResolvingConfig))
        else resolving_view(server_args)
        if hasattr(server_args, "_resolved_overrides")
        else server_args
    )
    explicit_unified = getattr(cfg, "attention_backend", None)
    explicit_prefill = getattr(cfg, "prefill_attention_backend", None)
    explicit_decode = getattr(cfg, "decode_attention_backend", None)
    if explicit_unified is not None or (
        explicit_prefill is not None and explicit_decode is not None
    ):
        return {}

    common_kwargs = dict(
        model_config=model_config,
        is_mla=is_mla,
        has_sliding_window=has_sliding_window,
        has_attention_sinks=has_attention_sinks,
        is_dsa=is_dsa,
        is_dsv4=is_dsv4,
        is_hybrid_linear=is_hybrid_linear,
        is_diffusion=is_diffusion,
        is_deterministic=is_deterministic,
    )

    if explicit_prefill is None and explicit_decode is None:
        unified = resolve_platform_attention_backend(
            build_attention_backend_request(
                server_args, hf_config, phase="both", **common_kwargs
            )
        )
        if unified is not None:
            return {"attention_backend": unified}
        if not is_out_of_tree_platform():
            return {}
        prefill = resolve_platform_attention_backend(
            build_attention_backend_request(
                server_args, hf_config, phase="prefill", **common_kwargs
            )
        )
        decode = resolve_platform_attention_backend(
            build_attention_backend_request(
                server_args, hf_config, phase="decode", **common_kwargs
            )
        )
        if prefill is not None and decode is not None:
            if prefill == decode:
                return {"attention_backend": prefill}
            return {
                "prefill_attention_backend": prefill,
                "decode_attention_backend": decode,
            }
        overrides: Dict[str, str] = {}
        if prefill is not None:
            overrides["prefill_attention_backend"] = prefill
        if decode is not None:
            overrides["decode_attention_backend"] = decode
        return overrides

    if not is_out_of_tree_platform():
        return {}
    missing_phase: AttentionPhase = "prefill" if explicit_prefill is None else "decode"
    resolved = resolve_platform_attention_backend(
        build_attention_backend_request(
            server_args, hf_config, phase=missing_phase, **common_kwargs
        )
    )
    if resolved is None:
        resolved = resolve_platform_attention_backend(
            build_attention_backend_request(
                server_args, hf_config, phase="both", **common_kwargs
            )
        )
    if resolved is None:
        return {}
    return {f"{missing_phase}_attention_backend": resolved}


def oot_triton_attention_fallback(subsystem: str) -> str:
    """Return ``"triton"`` on Triton-capable OOT platforms, else fail fast."""
    active_platform = _active_platform()
    if active_platform.capabilities.supports_triton:
        return "triton"
    require_out_of_tree_impl(
        active_platform,
        hook="resolve_attention_backend",
        subsystem=subsystem,
    )


def apply_platform_attention_fallback(
    cfg: Any,
    platform_overrides: Dict[str, str],
    fallback: Union[str, Callable[[], str]],
) -> Dict[str, str]:
    """Merge ``platform_overrides`` with a per-phase ``fallback`` for any unset phase.

    Preserves explicit per-phase choices on ``cfg`` and single-phase choices
    returned by ``resolve_platform_attention_overrides``:
    - If ``attention_backend`` or both per-phase backends are already set on
      ``cfg``, returns ``{}``.
    - If ``platform_overrides`` already covers every unset phase, returns
      ``platform_overrides`` without invoking ``fallback`` (also setting
      ``attention_backend`` when both effective phases match).
    - If neither phase is set on ``cfg`` or ``platform_overrides``, returns
      ``{"attention_backend": fallback_backend}``.
    - Otherwise fills only the remaining unset phase with ``fallback_backend``
      (also setting ``attention_backend`` when both effective phases match).
    """
    existing_prefill = getattr(cfg, "prefill_attention_backend", None)
    existing_decode = getattr(cfg, "decode_attention_backend", None)
    if getattr(cfg, "attention_backend", None) is not None or (
        existing_prefill is not None and existing_decode is not None
    ):
        return {}

    result = dict(platform_overrides)
    if "attention_backend" in result:
        return result

    prefill = result.get("prefill_attention_backend", existing_prefill)
    decode = result.get("decode_attention_backend", existing_decode)
    if prefill is not None and decode is not None:
        if prefill == decode:
            if existing_prefill is None and existing_decode is None:
                return {"attention_backend": prefill}
            result["attention_backend"] = prefill
        return result

    fallback_backend = fallback() if callable(fallback) else fallback
    if prefill is None and decode is None:
        return {"attention_backend": fallback_backend}

    if prefill is None:
        result["prefill_attention_backend"] = fallback_backend
        prefill = fallback_backend
    if decode is None:
        result["decode_attention_backend"] = fallback_backend
        decode = fallback_backend
    if prefill == decode:
        if existing_prefill is None and existing_decode is None:
            return {"attention_backend": prefill}
        result["attention_backend"] = prefill
    return result


def is_attention_backend_supported(
    backend: Optional[str],
    request: AttentionBackendRequest,
    builtin_allowed: Collection[str],
) -> bool:
    """Whether ``backend`` is accepted for ``request`` on the active platform.

    Consults ``current_platform.supports_attention_backend(backend, request)``
    first: ``True`` admits a platform-owned backend, ``False`` rejects even a
    built-in backend, and ``None`` defers to ``builtin_allowed``.
    """
    if backend is None:
        return False
    verdict = _active_platform().supports_attention_backend(backend, request)
    if verdict is not None:
        return bool(verdict)
    return backend in builtin_allowed


def effective_attention_backends(
    builtin_allowed: Collection[str],
    request: AttentionBackendRequest,
) -> tuple[str, ...]:
    """Return the effective allowlist for ``request`` on the active platform.

    In-tree platforms keep ``builtin_allowed`` unchanged. Out-of-tree platforms
    drop built-in entries explicitly rejected (``False``) by
    ``supports_attention_backend`` and append ``resolve_attention_backend`` if
    implemented.
    """
    platform = _active_platform()
    if not platform.is_out_of_tree():
        return tuple(builtin_allowed)
    allowed = [
        b
        for b in builtin_allowed
        if platform.supports_attention_backend(b, request) is not False
    ]
    try:
        resolved = platform.resolve_attention_backend(request)
        if resolved is None and request.phase != "both":
            resolved = platform.resolve_attention_backend(
                msgspec.structs.replace(request, phase="both")
            )
    except NotImplementedError:
        resolved = None
    if resolved is not None and resolved not in allowed:
        allowed.append(resolved)
    return tuple(allowed)


def format_unsupported_attention_backend_error(
    model_label: str,
    builtin_allowed: Collection[str],
    *,
    builtin_message: str,
    prefill_req: Optional[AttentionBackendRequest] = None,
    decode_req: Optional[AttentionBackendRequest] = None,
    request: Optional[AttentionBackendRequest] = None,
    prefill_backend: Optional[str] = None,
    decode_backend: Optional[str] = None,
    attention_backend: Optional[str] = None,
) -> str:
    """Format an attention-backend assertion message without contradicting OOT verdicts.

    In-tree platforms receive ``builtin_message`` verbatim. Out-of-tree
    platforms see the filtered effective allowlist and note explicit platform
    rejections.
    """
    platform = _active_platform()
    if not platform.is_out_of_tree():
        return builtin_message

    device_name = getattr(platform, "device_name", type(platform).__name__)
    if prefill_req is not None and decode_req is not None:
        eff_prefill = effective_attention_backends(builtin_allowed, prefill_req)
        eff_decode = effective_attention_backends(builtin_allowed, decode_req)
        rejected = []
        if (
            prefill_backend is not None
            and platform.supports_attention_backend(prefill_backend, prefill_req)
            is False
        ):
            rejected.append(f"prefill={prefill_backend!r}")
        if (
            decode_backend is not None
            and platform.supports_attention_backend(decode_backend, decode_req) is False
        ):
            rejected.append(f"decode={decode_backend!r}")
        reject_note = (
            f" (explicitly rejected by platform {device_name!r}: {', '.join(rejected)})"
            if rejected
            else ""
        )
        if eff_prefill == eff_decode:
            return (
                f"{model_label} on platform {device_name!r} requires one of "
                f"{list(eff_prefill)}, got prefill={prefill_backend!r}, "
                f"decode={decode_backend!r}{reject_note}"
            )
        return (
            f"{model_label} on platform {device_name!r} requires prefill in "
            f"{list(eff_prefill)} and decode in {list(eff_decode)}, got "
            f"prefill={prefill_backend!r}, decode={decode_backend!r}{reject_note}"
        )

    assert request is not None
    eff = effective_attention_backends(builtin_allowed, request)
    reject_note = ""
    if (
        attention_backend is not None
        and platform.supports_attention_backend(attention_backend, request) is False
    ):
        reject_note = f" (explicitly rejected by platform {device_name!r})"
    return (
        f"{model_label} on platform {device_name!r} requires one of "
        f"{list(eff)}, got {attention_backend!r}{reject_note}"
    )


def get_default_attn_backend(server_args: Any, use_mla_backend: bool, model_config):
    """
    Auto select the fastest attention backend.

    1. Models with MHA Architecture (e.g: Llama, QWen)
        1.1 We will turn on FA3 on hopper unless user use spec decode with topk > 1 or page_size > 1.
        1.2 Use trtllm_mha for SM100/SM103 (Blackwell B200/GB200/B300) excluding spec with topk > 1,
           when trtllm-gen ships kernels for the model's head dims. Otherwise use fa4 if it
           supports them (and for asymmetric K/V), else triton.
           Note: trtllm_mha does not support SM120, which will fall back to flashinfer.
        1.3 In other cases, we will use flashinfer if available and its FA2 prefill
            handles the model's head dims, otherwise use triton.
    2. Models with MLA Architecture and using FA3
        2.1 We will use FA3 backend on hopper.
        2.2 We will use Flashinfer backend on blackwell.
        2.3 Otherwise, we will use triton backend.
    """
    cfg = resolving_view(server_args)
    active_platform = _active_platform()
    request = build_attention_backend_request(
        server_args,
        model_config=model_config,
        is_mla=use_mla_backend,
    )
    platform_backend = resolve_platform_attention_backend(request)
    if platform_backend is not None:
        return platform_backend
    if active_platform.is_out_of_tree():
        if active_platform.capabilities.supports_triton:
            return "triton"
        require_out_of_tree_impl(
            active_platform,
            hook="resolve_attention_backend",
            subsystem="default attention backend",
        )

    if get_platform().is_mlu:
        return active_platform.get_default_attention_backend()

    # Whisper requires flashinfer for cross-attention CUDA graph support.
    if "WhisperForConditionalGeneration" in (
        model_config.hf_config.architectures or []
    ):
        return "flashinfer"

    if not use_mla_backend:
        # MHA architecture

        if (
            get_platform().is_sail or get_platform().is_hopper_with_cuda_12_3
        ) and is_no_spec_infer_or_topk_one(resolved_view(server_args)):
            # Note: flashinfer 0.6.1 caused performance regression on Hopper attention kernel
            # Before the kernel is fixed, we choose fa3 as the default backend on Hopper MHA
            # ref: https://github.com/sgl-project/sglang/issues/17411
            return "fa3"
        elif (
            get_platform().is_sm100
            and is_no_spec_infer_or_topk_one(resolved_view(server_args))
            and (
                cfg.speculative_algorithm is None
                or cfg.speculative_eagle_topk is not None
                or _forces_eagle_topk_one(cfg.speculative_algorithm)
            )
        ):
            return _sm100_mha_backend(model_config)
        elif get_platform().is_hip:
            return "aiter"
        elif is_mps():
            return "torch_native"
        else:
            # FlashInfer does not support attention sinks.
            if get_platform().has_flashinfer and not model_config.has_attention_sinks:
                if flashinfer_fa2_serves_head_dims(model_config):
                    return "flashinfer"
                logger.info(
                    "FlashInfer FA2 prefill does not support head_dim=%s "
                    "(v_head_dim=%s, swa_head_dim=%s, swa_v_head_dim=%s); "
                    "using triton.",
                    model_config.head_dim,
                    model_config.v_head_dim,
                    model_config.swa_head_dim,
                    model_config.swa_v_head_dim,
                )
            return "triton"
    else:
        # MLA architecture
        if get_platform().is_hopper_with_cuda_12_3:
            return "fa3"
        elif get_platform().is_sm100:
            return "flashinfer"
        elif get_platform().is_hip:
            head_num = model_config.get_num_kv_heads(cfg.tp_size)
            # TODO current aiter only support head number 16 or 128 head number
            if head_num == 128 or head_num == 16:
                return "aiter"
            else:
                return "triton"
        elif is_mps():
            return "torch_native"
        else:
            return "triton"


def _dspark_verify_on_decode_backend(backend: Optional[str], q_len: int) -> bool:
    """Whether the MLA decode backend can serve a q_len-wide target verify."""
    if backend == "trtllm_mla":
        return True
    if backend == "cutedsl_mla":
        # cute-dsl monolithic MLA decode folds the verify tokens into the head
        # dim (fold_sq), so it serves any DSPARK verify width. Needs flashinfer
        # >= 0.6.15 (older builds reject q_len >= 5).
        return True
    return False


def _is_mxfp4_pack_quantized(hf_config: Any) -> bool:
    qc = getattr(
        getattr(hf_config, "text_config", hf_config), "quantization_config", None
    )
    if not isinstance(qc, dict):
        return False
    groups = qc.get("config_groups") or {}
    return any(
        "mxfp4" in str(g.get("format", ""))
        for g in groups.values()
        if isinstance(g, dict)
    )


# TODO(hebiao064): Accelerate FA3 Spec Decode with topk > 1.
# TODO(hebiao064): Improve the acc rate for FA3 Spec Decode with topk == 1 and page_size > 1.
def is_no_spec_infer_or_topk_one(cfg):
    """``cfg`` is a resolving config view, not the published record: the
    resolution pipeline is the only caller, and it asks mid-resolution."""
    return cfg.speculative_eagle_topk is None or (
        cfg.speculative_eagle_topk == 1
        and (cfg.page_size == 1 or cfg.page_size is None)
    )


def require_static_dspark_ragged_verify(cfg: Any, context: str) -> None:
    if (cfg.speculative_algorithm or "").upper() != "DSPARK":
        return
    # lazy: ragged_verify imports torch at top level.
    from sglang.srt.speculative.ragged_verify import (
        RaggedVerifyMode,
        read_ragged_verify_mode,
    )

    ragged_mode = read_ragged_verify_mode()
    if ragged_mode is not RaggedVerifyMode.STATIC:
        raise ValueError(
            f"{context} requires SGLANG_RAGGED_VERIFY_MODE=static: "
            f"verify assumes a uniform window per request (got {ragged_mode.value!r})."
        )
