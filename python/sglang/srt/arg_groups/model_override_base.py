"""Registry and read views shared by model override providers.

Model-family modules in ``model_overrides/`` import this module without
creating a dependency back to ``overrides.py``.
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import is_mps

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
