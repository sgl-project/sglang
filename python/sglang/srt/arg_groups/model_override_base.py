"""Registry and read views shared by model override providers.

Model-family modules in ``model_overrides/`` import this module without
creating a dependency back to ``overrides.py``.
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import derive_attn_tp_size, get_platform
from sglang.srt.utils.device import is_gfx1250_supported, is_mps

logger = logging.getLogger(__name__)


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


# Text model types treated as dense regardless of expert-count fields.
_DENSE_TEXT_MODEL_TYPES = frozenset({"qwen3_5_text"})

# Families where a single expert is built as a dense MLP rather than an FusedMoE.
# HunYuan qualifies for both of its arches (models/hunyuan.py, _is_moe). For Bailing
# the behaviour is file-local, not family-wide: only models/bailing_moe_linear.py and
# models/bailing_moe_v3.py branch on `expert_num == 1`, inside their decoder layers;
# models/bailing_moe.py does not -- its _is_layer_sparse only compares layer_id to
# first_k_dense_replace -- so BailingMoeForCausalLM and BailingMoeV2ForCausalLM build
# FusedMoE at one expert and must stay refused: that is why these are exact names and
# not a BailingMoe prefix. The list also has to name the wrappers that *import* the
# layer rather than the model file itself -- models/bailing_mm_v3.py takes
# BailingMoeV3ForCausalLM and models/bailing_moe_nextn.py takes
# BailingMoELinearDecoderLayer directly, and neither is_nextn nor a vision tower
# changes that branch -- which is also why an exact set here is a maintenance trap:
# every future arch that reuses one of those layer classes silently needs a new entry.
_SINGLE_EXPERT_DENSE_ARCH_PREFIXES = ("HunYuan",)
_SINGLE_EXPERT_DENSE_ARCHS = frozenset(
    {
        "BailingMoeV2_5ForCausalLM",
        "BailingMoeV3ForCausalLM",
        "BailingMoeV3VLForConditionalGeneration",
        "BailingMoeForCausalLMNextN",
    }
)


def has_routed_experts(model_config: Any) -> bool:
    text_config = model_config.hf_text_config
    text_model_type = getattr(text_config, "model_type", None)
    if text_model_type in _DENSE_TEXT_MODEL_TYPES:
        return False
    # Dense configs of these models still carry an expert count.
    if text_model_type in ("nemotron_h", "nemotron_h_puzzle"):
        return "moe" in text_config.layers_block_type
    if text_model_type in ("gemma4", "gemma4_text"):
        return bool(getattr(text_config, "enable_moe_block", False))
    # A checkpoint that says `use_moe: false` is saying it builds no MoE layer,
    # whatever counts it carries: ERNIE 4.5 VL reads this field ahead of its
    # per-tower counts (models/ernie45_moe_vl.py, in `is_moe_layer`) and returns not-an-MoE for
    # every layer id. Only that family defines it on a config today.
    for config in (text_config, model_config.hf_config):
        if getattr(config, "use_moe", None) is False:
            return False
    # Whether a count of one still builds an FusedMoE is family-specific, so the bar
    # moves rather than the rule. HunYuan sends a single expert to a dense MLP: its
    # `_is_moe` asks for more than one, for both the int and the per-tower list
    # spelling, and the dense arch ships `num_experts: [1, 1]`. So do two of the three
    # Bailing model files -- `models/bailing_moe_linear.py` and
    # `models/bailing_moe_v3.py` each branch on `expert_num == 1` into `BailingMLP` --
    # while `models/bailing_moe.py` has no such branch: its `_is_layer_sparse` only
    # compares layer_id to first_k_dense_replace, so at zero every layer builds
    # FusedMoE even with one expert. Bailing is therefore listed by exact
    # architecture rather than by a `BailingMoe` prefix. Everything else builds the
    # layer at one: `models/qwen3_moe.py` refuses only when tp exceeds the count and
    # passes `config.num_experts` straight to FusedMoE, and `models/ernie45_vl.py`
    # feeds `max(config.moe_num_experts)` in -- so there a positive count is routed.
    # This is a whitelist keyed on architecture names; a property on the model class
    # would be the sturdier form, see the PR discussion.
    arch = (getattr(model_config.hf_config, "architectures", None) or [""])[0]
    threshold = (
        1
        if arch.startswith(_SINGLE_EXPERT_DENSE_ARCH_PREFIXES)
        or arch in _SINGLE_EXPERT_DENSE_ARCHS
        else 0
    )
    for config in (text_config, model_config.hf_config):
        for field in (
            "num_experts",
            "num_local_experts",
            "n_routed_experts",
            "moe_num_experts",
        ):
            value = getattr(config, field, None)
            if isinstance(value, int) and value > threshold:
                return True
            # ERNIE 4.5 VL carries a per-tower count, not one number, and builds
            # both halves from it (models/ernie45_vl.py and models/ernie45_moe_vl.py both read the field as a pair).
            if isinstance(value, (list, tuple)):
                if any(isinstance(v, int) and v > threshold for v in value):
                    return True
    return False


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


def local_worker_gpu_ids(cfg: Any) -> list[int]:
    """Sorted local GPU IDs the launcher places a worker on (empty under Ray)."""
    if cfg.use_ray:
        return []
    from sglang.srt.runtime_context import attn_dp_enabled_of
    from sglang.srt.utils.device import (
        local_worker_gpu_id,
        local_worker_rank_ranges,
    )

    pp_rank_range, tp_rank_range, pp_per_node, tp_per_node = local_worker_rank_ranges(
        nnodes=cfg.nnodes,
        node_rank=cfg.node_rank,
        pp_size=cfg.pp_size,
        tp_size=cfg.tp_size,
    )
    if ep_offset_joiner_of(cfg):
        # Offset joiners enumerate their full local TP span.
        tp_rank_range, tp_per_node = range(cfg.tp_size), cfg.tp_size
    num_dp_groups = 1 if attn_dp_enabled_of(cfg) else cfg.dp_size
    dp_stride = cfg.tp_size * cfg.pp_size * cfg.gpu_id_step
    return sorted(
        {
            local_worker_gpu_id(
                cfg.base_gpu_id,
                cfg.gpu_id_step,
                tp_per_node,
                tp_rank,
                pp_rank,
                pp_per_node,
                dp_gpu_offset=dp_rank * dp_stride,
            )
            for dp_rank in range(num_dp_groups)
            for pp_rank in pp_rank_range
            for tp_rank in tp_rank_range
        }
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
    return mamba_extra_buffer_of(cfg) and not (
        cfg.hybrid_cache_checkpoints_level == 2
        and cfg.hybrid_cache_checkpoint_policy == "prefill"
    )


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


class _IntelXpuMhaLimits(msgspec.Struct, frozen=True):
    paged_head_sizes: frozenset
    # page_size 1 gathers the KV cache into the no-page kernels.
    nopage_head_sizes: frozenset
    dtypes: frozenset
    soft_cap_head_sizes: frozenset
    alibi_head_sizes: frozenset
    paged_bidirectional_blocks: bool


# Keyed by get_xpu_arch. Read off src/FMHA{Prefill,Decode}Xe{20,35}.cmake and the
# checks in flash_attentionXe{20,35}.cpp, which agree in v0.6.0, v0.7.0 and v0.8.0.
_INTEL_XPU_MHA_LIMITS = {
    "xe2": _IntelXpuMhaLimits(
        paged_head_sizes=frozenset({64, 80, 96, 128, 192, 256, 512}),
        nopage_head_sizes=frozenset({64, 72, 80, 96, 128, 192, 256, 512}),
        # "mha_fwd only supports Half and BFloat16".
        dtypes=frozenset({torch.float16, torch.bfloat16}),
        # "logit soft-cap is only compiled for head_dim 128 and 256".
        soft_cap_head_sizes=frozenset({128, 256}),
        # alibi_slopes is "Supported for paged KV attention with head dimension 128".
        alibi_head_sizes=frozenset({128}),
        paged_bidirectional_blocks=True,
    ),
    # flash_attentionXe35 rejects fp16 q, softcap, ALiBi and bidirectional blocks.
    "xe3p": _IntelXpuMhaLimits(
        paged_head_sizes=frozenset({64, 128, 256}),
        nopage_head_sizes=frozenset({64, 72, 96, 128}),
        dtypes=frozenset({torch.bfloat16}),
        soft_cap_head_sizes=frozenset(),
        alibi_head_sizes=frozenset(),
        paged_bidirectional_blocks=False,
    ),
}
# Xe2's decode dispatch is built for q_group_size up to 16; Xe3P is held to it too.
_INTEL_XPU_MAX_Q_GROUP_SIZE = 16
# Both flash_attention sources reject sinks at any other head size.
_INTEL_XPU_SINK_HEAD_SIZE = 64
# _intel_xpu_page_constraint rewrites any other MHA page size, None included, to 128.
_INTEL_XPU_MHA_PAGE_SIZES = (1, 64, 128)
_INTEL_XPU_FALLBACK_PAGE_SIZE = 128

# grok.py caps attention logits at 30.0 when attn_logit_softcapping is absent;
# gemma2.py and flashattention_backend's has_softcap read an absent key as no
# cap, so the architecture decides what absence means.
_SOFT_CAP_WITHOUT_CONFIG_ARCHS = frozenset(
    {"Grok1ForCausalLM", "Grok1ModelForCausalLM"}
)

# gemma3_mm.py and gemma4_mm.py both hand the XPU backend per-token image-block
# ids from prepare_attn_masks, but _gemma4_overrides declares triton for every
# Gemma 4 arch before this pass runs, so only Gemma 3 reaches the check.
_BIDIRECTIONAL_IMAGE_BLOCK_ARCHS = frozenset({"Gemma3ForConditionalGeneration"})


def _standalone_hf_quant_config(model_config) -> dict:
    """The checkpoint's hf_quant_config.json, which ModelConfig reads but drops.

    ModelConfig._parse_quant_hf_config already downloaded this file to the HF
    cache (or read it in place), then kept only the quant method, so
    hf_quant_config stays empty for checkpoints that declare quantization
    nowhere else. get_quant_config reads the same file at load time, where its
    kv_cache_quant_algo does reach configure_kv_cache_dtype. Only the local or
    cached copy is read, so this pass never downloads.
    """
    import json
    import os

    path = model_config.model_path
    # Local-vs-repo split as _parse_quant_hf_config makes it: a local path that is
    # a file, such as a .gguf checkpoint, must not reach try_to_load_from_cache,
    # whose repo-id check raises HFValidationError. The join below then names a
    # path under a file, which open reports as the OSError this already handles.
    if os.path.exists(path):
        candidate = os.path.join(path, "hf_quant_config.json")
    else:
        from huggingface_hub import try_to_load_from_cache

        candidate = try_to_load_from_cache(
            path, "hf_quant_config.json", revision=model_config.revision
        )
        # A miss is None, a known-absent file a sentinel object.
        if not isinstance(candidate, str):
            return {}
    try:
        with open(candidate) as f:
            loaded = json.load(f)
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _in_config_quant_metadata(model_config) -> dict:
    """The quant config the weight loader resolves out of the HF config.

    ModelConfig.hf_quant_config carries only hf_config.quantization_config, but
    get_quant_config goes through resolve_checkpoint_quant_spec, which also reads
    text_config.quantization_config and compressed-tensors' compression_config.
    A kv_cache_scheme declared in either of those still reaches
    configure_kv_cache_dtype, so this pass has to read the same three sources.
    """
    from sglang.srt.model_loader.checkpoint_quantization import (
        resolve_checkpoint_quant_spec,
    )

    spec = resolve_checkpoint_quant_spec(model_config.hf_config)
    return {} if spec is None else spec.config


def _checkpoint_requests_fp8_kv_cache(model_config) -> bool:
    """Whether the checkpoint makes --kv-cache-dtype auto resolve to an fp8 pool.

    configure_kv_cache_dtype reads kv_cache_quant_algo off the quant config;
    compressed-tensors derives that "FP8" from a kv_cache_scheme instead, so any
    scheme counts here rather than restating the five clauses of
    CompressedTensorsKVCacheMethod.is_supported_scheme.
    """
    from sglang.srt.configs.model_config import unwrap_modelopt_quantization_config

    for raw in (
        _in_config_quant_metadata(model_config),
        _standalone_hf_quant_config(model_config),
    ):
        quant_config = unwrap_modelopt_quantization_config(raw or {})
        algo = quant_config.get("kv_cache_quant_algo")
        if isinstance(algo, str) and algo.upper() == "FP8":
            return True
        if isinstance(quant_config.get("kv_cache_scheme"), dict):
            return True
    return False


def _intel_xpu_kv_cache_is_unquantized(cfg: Any, model_config) -> bool:
    """Whether the KV pool lands in the compute dtype, which intel_xpu requires.

    forward_extend hardcodes k_descale/v_descale to None and passes q uncast, so
    the kernel's quantized-KV branch is unreachable from prefill and raises on an
    fp8 pool. Mirrors configure_kv_cache_dtype: "auto" keeps the model dtype, and
    an explicit bf16 pool needs a bf16 model to stay a no-op cast. A checkpoint
    that calibrated fp8 KV scales is refused either way, since its quant method
    still populates layer.k_scale.
    """
    import torch

    if _checkpoint_requests_fp8_kv_cache(model_config):
        return False
    if cfg.kv_cache_dtype == "auto":
        return True
    return (
        cfg.kv_cache_dtype in ("bf16", "bfloat16")
        and model_config.dtype == torch.bfloat16
    )


def _intel_xpu_graphs_fully_disabled(cfg: Any) -> bool:
    """Whether no phase captures graphs, which page_size 1 on intel_xpu requires.

    Mirrors cuda_graph_fully_disabled, which reads the published exec context and
    so is unavailable at resolution time. handle_cuda_graph_config and
    handle_xpu_backends both settle the phase backends before this pass.
    """
    from sglang.srt.model_executor.cuda_graph_config import Backend, CudaGraphConfig

    graph_config = cfg.cuda_graph_config
    # Before handle_cuda_graph_config the phases are unknown; assume capture.
    if not isinstance(graph_config, CudaGraphConfig):
        return False
    return (
        graph_config.decode.backend == Backend.DISABLED
        and graph_config.prefill.backend == Backend.DISABLED
    )


def _needs_xai_temperature_scaling(model_config) -> bool:
    """Whether attention needs Grok's xai temperature scaling.

    The triton kernels take xai_temperature_len and rescale the query; the XPU
    kernels have no such parameter, so the scaling would be dropped silently and
    the logits come out wrong rather than failing.
    """
    # Only Grok checkpoints declare this key; read as grok.py reads it.
    length = getattr(model_config.hf_config, "attn_temperature_len", -1)
    return isinstance(length, (int, float)) and length > 0


def _needs_logit_soft_cap(model_config) -> bool:
    """Whether attention will hand the kernel a nonzero logit soft-cap.

    Mirrors flashattention_backend's has_softcap, plus the two archs that cap
    without being told to. A zero or absent cap leaves the kernel's soft-cap
    path unused, so those configs are not restricted.
    """
    cap = getattr(model_config.hf_text_config, "attn_logit_softcapping", None)
    if cap is None:
        architecture = (model_config.hf_config.architectures or [None])[0]
        return architecture in _SOFT_CAP_WITHOUT_CONFIG_ARCHS
    return isinstance(cap, (int, float)) and cap > 0.0


def _needs_bidirectional_image_blocks(model_config) -> bool:
    """Whether image prefill will hand the backend a bidirectional-block mask.

    prepare_attn_masks only sets bidirectional_block_ids on an EXTEND batch
    carrying images, and only for the archs that implement it, so a text-only
    checkpoint or a Gemma 3 served without --enable-multimodal never does.
    Whether the mask covers the sliding layers alone is decided per forward and
    does not change that the kernel receives it.
    """
    architecture = (model_config.hf_config.architectures or [None])[0]
    return (
        model_config.is_multimodal and architecture in _BIDIRECTIONAL_IMAGE_BLOCK_ARCHS
    )


def _intel_xpu_page_major_kv_layout(cfg: Any) -> bool:
    """Whether the KV pool will be page-major, which no XPU kernel reads.

    handle_page_major_kv_layout gates on enable_page_major_kv_layout and derives
    it from enable_unified_memory, but that hook runs long after this pass, so
    the implication is applied here too. Its MHA allow-list is triton, fa3, fa4,
    flashinfer and trtllm_mha; intel_xpu would trip the assert at startup.
    """
    return bool(cfg.enable_page_major_kv_layout or cfg.enable_unified_memory)


def _intel_xpu_max_gqa_group(cfg: Any, model_config) -> Optional[int]:
    """The widest GQA group any attention layer gives the decode dispatch.

    Attention shards over the TP group left after attention DP and CP. Full
    layers take their Q-head count from get_max_num_attention_heads, which
    covers num_attention_heads_per_layer; a hybrid-SWA checkpoint can give its
    sliding layers their own K/V and Q head counts, and those layers reach the
    same dispatch. None means the head metadata was unreadable.
    """
    attn_tp_size = derive_attn_tp_size(
        tp_size=cfg.tp_size,
        attn_cp_size=cfg.attn_cp_size,
        attn_dp_size=cfg.attn_dp_size,
    )
    full_q_heads = model_config.get_max_num_attention_heads()
    # Optional on hf_text_config; same fallback gemma4_causal.py reads it with.
    # get_swa_num_kv_heads already falls back to the full-attention KV count, so
    # a model without sliding layers just repeats the full pair.
    swa_q_heads = (
        getattr(model_config.hf_text_config, "swa_num_attention_heads", None)
        or full_q_heads
    )
    groups = []
    for q_heads, kv_heads in (
        (full_q_heads, model_config.get_num_kv_heads(attn_tp_size)),
        (swa_q_heads, model_config.get_swa_num_kv_heads(attn_tp_size)),
    ):
        if not isinstance(q_heads, int) or not isinstance(kv_heads, int):
            return None
        if q_heads < 1 or kv_heads < 1:
            return None
        groups.append(max(1, q_heads // attn_tp_size) // kv_heads)
    return max(groups)


def _intel_xpu_chunk_fits_page(cfg: Any) -> bool:
    # check_server_args asserts this divisibility on the per-rank chunk that
    # handle_data_parallelism derives after this pass.
    chunk = cfg.chunked_prefill_size
    if chunk is None or chunk <= 0 or cfg.disaggregation_mode == "decode":
        return True
    page_size = cfg.page_size or _INTEL_XPU_FALLBACK_PAGE_SIZE
    return (chunk // cfg.attn_dp_size) % page_size == 0


def intel_xpu_mha_limits() -> Optional[_IntelXpuMhaLimits]:
    """The MHA kernel limits of this XPU's architecture; None for an unlisted one."""
    return _INTEL_XPU_MHA_LIMITS.get(get_platform().xpu_arch)


def intel_xpu_serves_model(cfg: Any, model_config) -> bool:
    """Whether the intel_xpu MHA kernels serve this model and KV-cache config.

    Each clause is a kernel limit that an unguarded default would hit at startup
    or the first forward, or would silently compute the wrong thing (asymmetric
    K/V, xai temperature scaling), so the default stays on triton instead. An
    explicit --attention-backend intel_xpu is not routed through here and still
    reaches the kernel.
    """
    limits = intel_xpu_mha_limits()
    if limits is None:
        return False
    if model_config.dtype not in limits.dtypes:
        return False
    if not _intel_xpu_kv_cache_is_unquantized(cfg, model_config):
        return False
    # SplitDecodeKernelRunner::initialize sizes V/O from params.d instead of
    # params.dv, writing out of bounds when the two differ.
    if model_config.has_asymmetric_kv:
        return False
    head_dims = {qk for qk, _vo in _attn_head_dim_pairs(model_config)}
    if not head_dims.issubset(limits.paged_head_sizes):
        return False
    if cfg.page_size == 1 and not head_dims.issubset(limits.nopage_head_sizes):
        return False
    # Any other head size raises inside torch.ops.sgl_kernel.fwd on the first forward.
    if _needs_logit_soft_cap(model_config) and not head_dims.issubset(
        limits.soft_cap_head_sizes
    ):
        return False
    if model_config.has_attention_sinks and head_dims != {_INTEL_XPU_SINK_HEAD_SIZE}:
        return False
    # page_size 1 routes through mha_fwd_nopage, which takes no sink pointer.
    if model_config.has_attention_sinks and cfg.page_size == 1:
        return False
    # ModelConfig sets use_alibi for Baichuan only, hence the getattr.
    # page_size 1 raises "alibi_slopes requires page_size > 1" in sgl_kernel.
    if getattr(model_config, "use_alibi", False) and (
        not head_dims.issubset(limits.alibi_head_sizes) or cfg.page_size == 1
    ):
        return False
    # The same no-page path carries no block mask either: "bidirectional_block_ids
    # (bidirectional-block mask) requires page_size > 1". Xe2's paged sizes keep it.
    if _needs_bidirectional_image_blocks(model_config) and (
        cfg.page_size == 1 or not limits.paged_bidirectional_blocks
    ):
        return False
    if _needs_xai_temperature_scaling(model_config):
        return False
    if _intel_xpu_page_major_kv_layout(cfg):
        return False
    # An explicit page size the kernels lack would be rewritten to 128.
    if cfg.page_size is not None and cfg.page_size not in _INTEL_XPU_MHA_PAGE_SIZES:
        return False
    if not _intel_xpu_chunk_fits_page(cfg):
        return False
    gqa_group = _intel_xpu_max_gqa_group(cfg, model_config)
    if gqa_group is None or gqa_group > _INTEL_XPU_MAX_Q_GROUP_SIZE:
        return False
    # sgl_kernel serves MHA page_size 1 by compacting the page table and reading
    # seqlens.max().item(), neither of which a graph records; page_size None
    # resolves to 128 later and pages normally.
    if cfg.page_size == 1 and not _intel_xpu_graphs_fully_disabled(cfg):
        return False
    # The hybrid-Mamba strategy resolves before this pass; its no_buffer arm
    # makes _intel_xpu_page_constraint force page_size 1, which the XPU graph
    # path rejects. extra_buffer pages normally and stays eligible.
    if (
        cfg.page_size is None
        and cfg.uses_mamba_radix_cache
        and cfg.mamba_radix_cache_strategy == "no_buffer"
    ):
        return False
    return True


def _gfx1250_keeps_aiter_mha(model_config: Any) -> bool:
    """Whether a non-MLA model stays on aiter on gfx1250, although aiter builds
    paged_attention_ragged and the CK batch prefill for GFX9 only. Drop once it has both."""
    return (
        envs.SGLANG_USE_AITER_UNIFIED_ATTN.get()
        # No other backend reads this KV layout.
        or envs.SGLANG_AITER_KV_CACHE_LAYOUT.get().lower() == "vectorized_5d"
        # A sliding-window KV pool runs on unified_attention;
        # _hybrid_swa_memory_backend_disable drops the pool of layer_types-only models.
        or (model_config.is_hybrid_swa and not model_config.is_layer_types_hybrid_swa)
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
    # OOT platforms provide their own default attention backend.
    if current_platform.is_out_of_tree():
        return current_platform.get_default_attention_backend()

    if get_platform().is_mlu:
        return current_platform.get_default_attention_backend()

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
            if is_gfx1250_supported() and not _gfx1250_keeps_aiter_mha(model_config):
                return "triton"
            return "aiter"
        elif (
            get_platform().is_xpu
            and cfg.speculative_algorithm is None
            and intel_xpu_serves_model(cfg, model_config)
        ):
            # Spec decode keeps triton: intel_xpu moves page_size to 128, which
            # eagle topk > 1 rejects, and topk is only resolved after this pass.
            return "intel_xpu"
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
