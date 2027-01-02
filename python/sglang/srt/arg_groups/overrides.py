# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Configuration declarations and model override dispatch.

Declarations preserve raw ServerArgs inputs and are applied in order, last
writer wins. Read them through ``resolution_result`` or published config bags.
Model providers use ``MODEL_OVERRIDES`` for constants or
``register_model_override`` for functions returning field-value dictionaries.
"""

from __future__ import annotations

import json
import logging
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from sglang.srt.arg_groups import model_override_base
from sglang.srt.arg_groups.arg_utils import (
    field_names,
    is_record,
    resolvable_fields,
    with_fallback,
)
from sglang.srt.arg_groups.model_override_base import (
    ResolvedView,
    ResolvingConfig,
    _declaration_overlay,
    _invoke_provider,
    _register_for,
    attention_backends_of,
    decode_state_free_radix_of,
    ep_offset_joiner_of,
    flashinfer_fa2_serves_head_dims,
    get_default_attn_backend,
    intel_xpu_serves_model,
    is_attention_backend_not_set,
    mamba_extra_buffer_of,
    model_config_of,
    record_of,
    register_model_override_predicate,
    resolved_view,
    resolving_view,
    use_mla_backend,
)
from sglang.srt.arg_groups.prefill_buffer_ceiling import prefill_buffer_ceiling_of
from sglang.srt.utils.aiter import use_aiter

logger = logging.getLogger(__name__)
from sglang.srt.configs.inkling2 import INKLING2_ARCHS
from sglang.srt.configs.quant_utils import (
    LOADER_RESOLVED_QUANT_METHODS,
    get_quantization_config,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import (
    attn_dp_enabled_of,
    get_context,
    get_platform,
    num_dp_ranks_of,
)
from sglang.srt.utils.device import (
    is_confidential_compute,
    is_fi_a2a_supported,
    is_gfx95_supported,
    xpu_has_xmx_support,
)

# Registered post-process passes. This is a registry, not an execution order:
# each pass is invoked from its own slot via run_post_process_pass.
POST_PROCESS_PASSES: List[Callable[..., dict]] = []


def register_post_process(fn: Callable[..., dict]) -> Callable[..., dict]:
    """Register a post-process pass: ``fn(view) -> {field: resolved_value}``.

    The pass reads a :class:`ResolvedView` (post-model-override state) and
    must not mutate anything; validations may live in a pass (read + raise).
    """
    POST_PROCESS_PASSES.append(fn)
    return fn


def run_post_process_pass(server_args: Any, fn: Callable[..., dict]) -> None:
    """Run a pass against the current resolution snapshot and record its decisions.

    After publication, only validation passes returning an empty dict are allowed;
    Engine restart may re-run those validations on the same record.
    """

    declared = fn(ResolvedView(server_args, overlay=_declaration_overlay(server_args)))
    if not isinstance(declared, dict):
        raise TypeError(
            f"post-process pass {fn.__qualname__} must return a dict, "
            f"got {type(declared).__name__}"
        )
    if declared:
        declare_resolution(server_args, fn.__qualname__, **declared)
        validate_declarations(server_args, [(fn.__qualname__, dict(declared))])


def declare_resolution(server_args: Any, source: str, **fields: Any) -> None:
    """Append field decisions without changing raw inputs.

    Reject unknown fields and declarations on the published record. After
    publication, use ``RuntimeContext.override`` to update config bags.
    """
    if is_record(server_args):
        unknown = sorted(set(fields) - field_names(type(server_args)))
        if unknown:
            raise AttributeError(f"{source}: {unknown} are not ServerArgs fields")
    try:
        published = get_context().server_args
    except ValueError:
        published = None
    if published is server_args:
        raise ValueError(
            f"{source}: declared on the published config; the stash is "
            "projected at publish and never again, so this would be a silent "
            "no-op -- post-publish changes go to the bags via "
            "get_context().override(...)"
        )
    stash = getattr(server_args, "_resolved_overrides", None)
    if stash is None:
        stash = []
        server_args._resolved_overrides = stash
    stash.append((source, dict(fields)))


class _ForeignDefaults:
    """Capture plugin writes while reading through the current resolving view."""

    __slots__ = ("_cfg", "_written")

    def __init__(self, server_args: Any):
        object.__setattr__(self, "_cfg", resolving_view(server_args))
        object.__setattr__(self, "_written", {})

    def __getattr__(self, name: str) -> Any:
        written = object.__getattribute__(self, "_written")
        if name in written:
            return written[name]
        return getattr(object.__getattribute__(self, "_cfg"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__getattribute__(self, "_written")[name] = value


def record_foreign_defaults(
    server_args: Any, source: str, resolve: Callable[[Any], Any]
) -> Any:
    """Run a plugin resolver, declare its field writes, and return its result.

    Ignore non-field writes. Non-record test objects are passed through directly.
    """
    if not is_record(server_args):
        return resolve(server_args)
    recorder = _ForeignDefaults(server_args)
    result = resolve(recorder)
    written = {
        name: value
        for name, value in object.__getattribute__(recorder, "_written").items()
        if name in field_names(type(server_args))
    }
    if written:
        declare_resolution(server_args, source, **written)
    return result


def caller_supplied(server_args: Any, field: str) -> bool:
    return server_args._raw_input[field] is not None


def resolution_result(server_args: Any, field: str, default: Any = None) -> Any:
    """Read the last declaration, then raw input, then the declared fallback.

    Records without a raw-input snapshot fall back to their current fields.
    """
    for _source, declared in reversed(
        getattr(server_args, "_resolved_overrides", None) or ()
    ):
        if field in declared:
            return declared[field]
    raw = getattr(server_args, "_raw_input", None)
    if raw is not None and field in raw:
        return with_fallback(type(server_args), field, raw[field])
    return with_fallback(type(server_args), field, getattr(server_args, field, default))


def pre_capture_activation_reserve_mb_of(cfg: Any, gpu_mem: Optional[float]) -> float:
    """Return the activation reserve in MB before CUDA graph capture."""
    if cfg.disaggregation_mode == "decode":
        running_requests = (
            cfg.max_running_requests or cfg.cuda_graph_config.decode.max_bs or 1
        )
        activation_tokens = max(
            running_requests * (cfg.speculative_num_draft_tokens or 1), 2048
        )
    elif cfg.chunked_prefill_size > 0:
        activation_tokens = max(cfg.chunked_prefill_size, 2048)
    else:
        activation_tokens = max(cfg.max_prefill_tokens, 2048)
    reserved_mem = 512 + activation_tokens * 1.5 + cfg.tp_size * cfg.pp_size / 8 * 1024
    if gpu_mem is not None and gpu_mem > 60 * 1024:
        reserved_mem = max(reserved_mem, 10 * 1024)
    return reserved_mem


def kv_event_block_size_of(cfg: Any) -> int:
    """Width KV events are emitted at.

    Under DCP the radix tree pages at ``page_size * dcp_size``
    (`mem_cache/tree_cache_builder.py`), and subscribers key on this.
    """
    return cfg.page_size * cfg.dcp_size


def modelexpress_config_of(cfg: Any) -> dict:
    """``modelexpress_config`` parsed.

    It is a JSON string (or an already-parsed dict) rather than a leaf of its
    own, so everything that wants a key out of it goes through here -- one parse,
    for every reader.
    """
    raw = cfg.modelexpress_config
    if raw is None:
        return {}
    if isinstance(raw, str):
        return json.loads(raw)
    return raw


def modelexpress_url_of(cfg: Any) -> Optional[str]:
    """The modelexpress endpoint a config-shaped object points at."""
    return modelexpress_config_of(cfg).get("url")


def modelexpress_transport_of(cfg: Any) -> str:
    """The modelexpress transport a config-shaped object asks for.

    The shared parse for the transfer-engine gate
    (`remote_instance_transfer_engine_of`) and any bag reader.
    """
    return modelexpress_config_of(cfg).get("transport", "nixl")


def remote_instance_transfer_engine_of(cfg: Any, load_format: Any = None) -> bool:
    """Whether remote-instance weight loading runs over the transfer engine.

    ``load_format`` overrides the config's: a draft runner loading under
    ``--speculative-draft-load-format`` needs its own transfer engine. Every
    input is a ``model`` leaf, so the published ``model`` bag answers it."""
    if cfg.remote_instance_weight_loader_start_seed_via_transfer_engine:
        return True
    if (load_format or cfg.load_format) != "remote_instance":
        return False
    backend = cfg.remote_instance_weight_loader_backend
    return backend == "transfer_engine" or (
        backend == "modelexpress"
        and modelexpress_transport_of(cfg) == "transfer_engine"
    )


def mamba_extra_buffer_lazy_of(cfg: Any) -> bool:
    """The lazy variant of :func:`mamba_extra_buffer_of`."""
    return (
        mamba_extra_buffer_of(cfg)
        and cfg.mamba_radix_cache_strategy == "extra_buffer_lazy"
    )


def mamba_path_state_cap_of(cfg: Any) -> int:
    """The per-path Mamba state cap the tree enforces."""
    if cfg.mamba_max_states_per_path is not None:
        return cfg.mamba_max_states_per_path
    if cfg.hybrid_cache_checkpoints_level >= 3:
        return -1
    return 2 if cfg.hybrid_cache_checkpoint_policy == "both" else 1


def collect_model_override_declarations(
    architecture: str, server_args: Any, hf_config: Any
) -> List[Tuple[str, Dict[str, Any]]]:
    """Collect ``(source, declaration)`` pairs for one architecture.

    Application order (last writer wins downstream in the gate): the constant
    ``MODEL_OVERRIDES`` entry first, then exact-keyed callables in
    registration order, then matching predicate-keyed callables in
    registration order. Empty declarations are dropped.
    """
    # Off the module, not through the imported names: the registrars append to
    # the base's objects, and a copied name here would be a second binding.
    declarations: List[Tuple[str, Dict[str, Any]]] = []
    const = model_override_base.MODEL_OVERRIDES.get(architecture)
    if const:
        declarations.append((f"MODEL_OVERRIDES[{architecture!r}]", dict(const)))
    for fn in model_override_base._MODEL_OVERRIDE_FNS.get(architecture, ()):
        declared = _invoke_provider(fn, server_args, hf_config)
        if declared:
            declarations.append((fn.__qualname__, dict(declared)))
    for predicate, fn in model_override_base._PREDICATE_OVERRIDE_FNS:
        if predicate(architecture):
            declared = _invoke_provider(fn, server_args, hf_config)
            if declared:
                declarations.append((fn.__qualname__, dict(declared)))
    return declarations


# Importing the package is what registers the per-model declarations.
import sglang.srt.arg_groups.model_overrides  # noqa: F401


@_register_for(
    "MuseSparkForConditionalGeneration",
)
def _muse_spark_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    overrides: Dict[str, Any] = {}
    if cfg.enable_tf32_matmul is None:
        overrides["enable_tf32_matmul"] = True
        logger.info("Enable TF32 matmul by default for Muse Spark")
    if cfg.kv_cache_dtype == "auto":
        logger.info("Use fp8_e4m3 KV cache by default for Muse Spark")
        overrides["kv_cache_dtype"] = "fp8_e4m3"
    if cfg.mm_enable_dp_encoder is None and cfg.attn_dp_size > 1:
        # NaViT shards over the full TP group only, so attention TP narrower
        # than TP needs the replicated (data-parallel) encoder.
        logger.info(
            "Enable the data-parallel mm encoder for Muse Spark under attention DP"
        )
        overrides["mm_enable_dp_encoder"] = True
    return overrides


@_register_for("ZayaForCausalLM")
def _zaya_overrides(server_args: Any, hf_config: Any) -> dict:
    from sglang.srt.configs.zaya import ZayaConfig

    cfg = resolving_view(server_args)
    if attn_dp_enabled_of(cfg):
        raise ValueError(
            "ZayaForCausalLM does not support data-parallel attention "
            "(--enable-dp-attention). Disable DP attention or use tensor parallelism."
        )
    zaya_use_eda = hf_config.zaya_use_eda if isinstance(hf_config, ZayaConfig) else True
    if cfg.pp_size > 1 and zaya_use_eda:
        raise ValueError(
            "ZayaForCausalLM with EDA routing (zaya_use_eda=True) does not "
            "support pipeline parallelism (--pp-size > 1)."
        )
    # Zaya's no-buffer convolution state requires unit pages. The SM100
    # defaults (TRTLLM MHA and FA4) both force larger pages.
    if get_platform().is_sm100 and not cfg.disable_radix_cache:
        if "fa4" in (
            cfg.attention_backend,
            cfg.prefill_attention_backend,
            cfg.decode_attention_backend,
        ):
            raise ValueError(
                "Zaya requires page size 1 with radix caching on SM100. "
                "Use --attention-backend triton instead of fa4."
            )
        if cfg.attention_backend is None:
            return {"attention_backend": "triton"}
    return {}


@register_model_override_predicate(
    lambda arch: (
        "Step3p5ForCausalLM" in arch or "Step3p7ForConditionalGeneration" in arch
    )
)
def _step3p_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    overrides: Dict[str, Any] = {}
    if is_attention_backend_not_set(cfg):
        if get_platform().is_blackwell:
            logger.info("Auto-select fa4 attention backend for Step3p7 on Blackwell.")
            overrides["attention_backend"] = "fa4"
        elif get_platform().is_sm90:
            logger.info("Auto-select fa3 attention backend for Step3p7 on Hopper.")
            overrides["attention_backend"] = "fa3"
    if cfg.speculative_algorithm == "EAGLE":
        logger.info(
            "Enable multi-layer EAGLE speculative decoding for Step3p5ForCausalLM model."
        )
        overrides["enable_multi_layer_eagle"] = True
    if cfg.enable_hierarchical_cache:
        logger.warning(
            "Reset swa_full_tokens_ratio to 1.0 for Step3p5ForCausalLM model with hierarchical cache"
        )
        overrides["swa_full_tokens_ratio"] = 1.0
        logger.warning(
            "Disable hybrid SWA memory for Step3p5ForCausalLM model with hierarchical cache"
        )
        overrides["disable_hybrid_swa_memory"] = True
    return overrides


# ---------------------------------------------------------------------------
# Post-process passes (normalization stage).
# ---------------------------------------------------------------------------


# Keep this hybrid-model set in sync with model_hook.handle_model_specific_adjustments.
_MAMBA_RADIX_CACHE_ARCHS = frozenset(
    {
        "KimiLinearForCausalLM",
        "KimiK3ForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
        "BailingMoeV2_5ForCausalLM",
        "BailingMoeV3ForCausalLM",
        "BailingMoeV3VLForConditionalGeneration",
        "Qwen3NextForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
        "InternS2PreviewForConditionalGeneration",
        "InternS2MobiusForConditionalGeneration",
        "Qwen3_5ForConditionalGeneration",
        # Text-only entries of the same hybrid stack (models/qwen3_5_text.py);
        # Qwen3.8-2.4T-A95B ships as Qwen3_5MoeForCausalLM.
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5ForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "MiniCPMV4_6ForConditionalGeneration",
        "MiniCPMV4_7ForConditionalGeneration",
        "NemotronHForCausalLM",
        "NemotronHPuzzleForCausalLM",
        "Lfm3ForCausalLM",
        "Lfm3VlForConditionalGeneration",
        "Lfm3AudioForConditionalGeneration",
        "NemotronH_Nano_Omni_Reasoning_V3",
        "NemotronH_Omni_Reasoning_V3",
        "FalconH1ForCausalLM",
        "JetNemotronForCausalLM",
        "JetVLMForConditionalGeneration",
        "Lfm2ForCausalLM",
        "Lfm2MoeForCausalLM",
        "ZayaForCausalLM",
        "Glm5NextForConditionalGeneration",
    }
)

# Architectures that support the extra_buffer mamba radix cache strategy.
# Registry specs opt in through `support_mamba_cache_extra_buffer` instead.
_MAMBA_EXTRA_BUFFER_ARCHS = frozenset(
    {
        "KimiLinearForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        # Text-only entries of the same hybrid stack (models/qwen3_5_text.py);
        # Qwen3.8-2.4T-A95B ships as Qwen3_5MoeForCausalLM.
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5ForCausalLM",
        "Qwen3NextForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "InternS2PreviewForConditionalGeneration",
        "MiniCPMV4_6ForConditionalGeneration",
        "MiniCPMV4_7ForConditionalGeneration",
        "BailingMoeV2_5ForCausalLM",
        "BailingMoeV3ForCausalLM",
        "BailingMoeV3VLForConditionalGeneration",
        "FalconH1ForCausalLM",
        "GraniteMoeHybridForCausalLM",
        "Glm5NextForConditionalGeneration",
        "NemotronHForCausalLM",
        "NemotronHPuzzleForCausalLM",
        "Lfm3ForCausalLM",
        "Lfm3VlForConditionalGeneration",
        "Lfm3AudioForConditionalGeneration",
        "NemotronH_Nano_Omni_Reasoning_V3",
        "NemotronH_Omni_Reasoning_V3",
        # KDA-based: same MambaPool ping-pong machinery as GDN; requires the
        # KDA backend's track-snapshot writes (decode + extend) so donated
        # slots hold real states for prefix-cache restores.
        "KimiK3ForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
        # Inkling asserts enable_mamba_extra_buffer and _inkling_overrides pins it,
        # so validate_mamba_extra_buffer runs for these archs and must accept them.
        "InklingForConditionalGeneration",
        "InklingForConditionalGenerationMTP",
        *INKLING2_ARCHS,
    }
)


def supports_mamba_cache_extra_buffer(view: Any, hf_config: Any) -> bool:
    """Whether the model of ``hf_config`` supports the extra_buffer strategy on
    the configured linear-attention backend (pure read)."""
    from sglang.srt.configs.linear_attn_model_registry import get_linear_attn_spec
    from sglang.srt.platforms import current_platform

    if hf_config.architectures[0] == "Lfm3ForCausalLM" and get_platform().is_hip:
        # HIP has no extra-buffer hand-off for LFM3 conv-state checkpointing.
        return False
    spec = get_linear_attn_spec(hf_config)
    model_arch = hf_config.architectures[0]
    if model_arch in _MAMBA_EXTRA_BUFFER_ARCHS or (
        spec is not None and spec.support_mamba_cache_extra_buffer
    ):
        return current_platform.supports_linear_attn_extra_buffer(
            view.linear_attn_backend, hf_config
        )
    return False


@register_post_process
def _mamba_radix_cache_resolution(view: Any) -> dict:
    """Resolve hybrid-Mamba cache settings using the current page size and overlap policy."""
    from sglang.srt.configs.linear_attn_model_registry import get_linear_attn_spec

    hf_config = model_config_of(view).hf_config
    model_arch = hf_config.architectures[0]

    in_branch = model_arch in _MAMBA_RADIX_CACHE_ARCHS
    if model_arch == "Lfm2VlForConditionalGeneration":
        in_branch = get_platform().is_xpu
    if model_arch == "GraniteMoeHybridForCausalLM":
        in_branch = any(
            layer_type == "mamba"
            for layer_type in getattr(hf_config, "layer_types", [])
        )
    # Specs registered by config predicate (archs=[]) are only reachable
    # through the HF config, not the architecture name.
    spec = get_linear_attn_spec(hf_config)
    if not ((spec is not None and spec.uses_mamba_radix_cache) or in_branch):
        return {}

    if view.disable_radix_cache:
        return {}

    declared: Dict[str, Any] = {"uses_mamba_radix_cache": True}
    if view.mamba_radix_cache_strategy == "auto":
        wants_overlap = not view.disable_overlap_schedule
        # The backend page-size snaps run later in the pass chain, so a page-1
        # request on e.g. FlashMLA still lands on a paged cache.
        page_size = _backend_snapped_page_size(view)
        wants_paging = page_size is not None and page_size > 1
        if (
            wants_overlap or wants_paging or _intel_xpu_pages_by_default(view)
        ) and supports_mamba_cache_extra_buffer(view, hf_config):
            declared["mamba_radix_cache_strategy"] = "extra_buffer"
        else:
            declared["mamba_radix_cache_strategy"] = "no_buffer"
            declared["disable_overlap_schedule"] = True
    return declared


@register_post_process
def _dsa_kv_cache_dtype_default(view: Any) -> dict:
    """Default DSA KV-cache dtype before resolving split attention backends."""
    from sglang.srt.configs.model_config import (
        get_dsa_config,
        is_deepseek_dsa,
        is_kimi_k31,
    )

    hf_config = model_config_of(view).hf_config
    kimi_k31 = is_kimi_k31(hf_config)
    if hf_config.architectures[0] not in _DEEPSEEK_FAMILY_ARCHS and not kimi_k31:
        return {}
    if not is_deepseek_dsa(hf_config):
        return {}
    if get_platform().is_npu:
        return {}
    if get_platform().is_xpu:
        if view.kv_cache_dtype == "auto":
            logger.warning(
                "Setting KV cache dtype to bfloat16 for DeepSeek DSA on XPU."
            )
            return {"kv_cache_dtype": "bfloat16"}
        return {}
    if get_platform().is_mlu:
        return {"kv_cache_dtype": "bfloat16"} if view.kv_cache_dtype == "auto" else {}

    if kimi_k31:
        return _kimi_k31_kv_cache_dtype(view)

    import torch

    major, _ = torch.cuda.get_device_capability()

    # If user specified a backend but didn't explicitly set kv_cache_dtype,
    # suggest them to be explicit about kv_cache_dtype to avoid surprises
    if (
        view.dsa_prefill_backend is not None or view.dsa_decode_backend is not None
    ) and view.kv_cache_dtype == "auto":
        logger.warning(
            "When specifying --dsa-prefill-backend or --dsa-decode-backend, "
            "you should also explicitly set --kv-cache-dtype (e.g., 'fp8_e4m3' or 'bfloat16'). "
            "DeepSeek V3.2 defaults to FP8 KV cache which may not be compatible with all backends."
        )

    kv_cache_dtype = view.kv_cache_dtype
    has_attention_sinks = bool(getattr(hf_config, "learnable_sink", False))
    if has_attention_sinks and kv_cache_dtype not in (
        "auto",
        "bf16",
        "bfloat16",
        "fp8_e4m3",
    ):
        raise ValueError(
            "Learnable DSA attention sinks require a bfloat16 or fp8_e4m3 KV cache; "
            f"got kv_cache_dtype={kv_cache_dtype}."
        )
    if kv_cache_dtype == "auto":
        checkpoint_allows_fp8 = getattr(
            get_dsa_config(hf_config), "dsa_fp8_kv_cache", True
        )
        # gfx950 reports capability 9.x, but its triton/tilelang DSA kernels
        # take fp8 KV and the gfx950-tuned sparse-MLA path requires it. The raw
        # fp8 MLA layout is only read back on the aiter path (forward_mha.py).
        hip_gfx95_fp8 = (
            use_aiter()
            and is_gfx95_supported()
            and view.dsa_prefill_backend in (None, "triton", "tilelang")
            and view.dsa_decode_backend in (None, "triton", "tilelang")
        )
        kv_cache_dtype = (
            "fp8_e4m3"
            if (major >= 10 or hip_gfx95_fp8)
            and not has_attention_sinks
            and checkpoint_allows_fp8
            else "bfloat16"
        )
        logger.warning(
            f"Setting KV cache dtype to {kv_cache_dtype} for DeepSeek DSA "
            f"(device capability major {major})."
        )
    if kv_cache_dtype == "bf16":
        kv_cache_dtype = "bfloat16"
    assert kv_cache_dtype in [
        "bfloat16",
        "fp8_e4m3",
    ], "DeepSeek DSA only supports bf16/bfloat16 or fp8_e4m3 kv_cache_dtype"
    if kv_cache_dtype != view.kv_cache_dtype:
        return {"kv_cache_dtype": kv_cache_dtype}
    return {}


def _check_dsa_backend_constraints(
    kv_cache_dtype: str,
    prefill_backend: Optional[str],
    decode_backend: Optional[str],
    *,
    hip: bool,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    dcp_size: int = 1,
    disaggregation_mode: str = "null",
    shared_kv: bool = False,
) -> None:
    """Validate DSA backend / platform / kv-cache-dtype constraints."""
    from sglang.srt.configs.model_config import is_q8_raw_fp8_nope_layout

    chosen = {prefill_backend, decode_backend}

    # A TRTLLM or Prims-TS consumer makes the shared pool store raw FP8 rows, which the
    # other backend's scaled-FP8 / BF16 kernels cannot read.
    if (
        shared_kv
        and not hip
        and kv_cache_dtype == "fp8_e4m3"
        and disaggregation_mode == "null"
        and (prefill_backend in ("trtllm", "prims_ts"))
        != (decode_backend in ("trtllm", "prims_ts"))
    ):
        raise ValueError(
            f"FP8 KV with --dsa-prefill-backend {prefill_backend!r} and "
            f"--dsa-decode-backend {decode_backend!r} is unsupported: trtllm and "
            "prims_ts store raw FP8 rows that the other backend cannot read. "
            "Use raw FP8 backends for both phases, or choose BF16-compatible "
            "backends with --kv-cache-dtype bfloat16."
        )

    # The SM100/SM103/SM107 check is check_prims_ts_sparse_mla_support, at backend init.
    if "prims_ts" in chosen and (hip or kv_cache_dtype != "fp8_e4m3"):
        raise ValueError(
            "The prims_ts DSA backend needs CUDA and --kv-cache-dtype fp8_e4m3."
        )

    rocm_only = {"triton"} & chosen
    if not hip and rocm_only:
        raise ValueError(
            f"The {'/'.join(sorted(rocm_only))} DSA backend is only supported on "
            "ROCm/HIP. Pick an alternative DSA backend for CUDA "
            "(flashmla_kv on Hopper, trtllm on Blackwell)."
        )

    if hip and dcp_size > 1:
        no_dcp_path = chosen - {"triton", None}
        if no_dcp_path:
            raise ValueError(
                f"The {'/'.join(sorted(no_dcp_path))} DSA backend has no DCP path "
                "on ROCm; use --dsa-prefill-backend triton --dsa-decode-backend "
                "triton with --dcp-size > 1."
            )

    if hip or kv_cache_dtype != "fp8_e4m3" or "tilelang" not in chosen:
        return
    native_raw_nope = is_q8_raw_fp8_nope_layout(
        prefill_backend=prefill_backend,
        decode_backend=decode_backend,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
    )
    if not native_raw_nope and (
        prefill_backend != "tilelang" or decode_backend != "tilelang"
    ):
        raise ValueError(
            "CUDA TileLang FP8 KV requires both DSA backends to be tilelang, "
            "or Q8 prefill with TileLang decode and a 512-dim NoPE layout; "
            "raw and scaled FP8 KV layouts cannot be mixed."
        )
    if dcp_size > 1:
        raise ValueError("CUDA TileLang FP8 KV does not support --dcp-size > 1.")

    import torch

    major, minor = torch.cuda.get_device_capability()
    if native_raw_nope and major != 9:
        raise ValueError("Native raw FP8 NoPE sparse prefill requires SM90.")
    if (major, minor) < (8, 9):
        raise ValueError("CUDA TileLang FP8 KV requires SM89 or newer.")


# FlashInfer v0.7.0.post1-v0.7.4 TllmGenFmhaRunner (fmhaRunner.cuh) accepts only these SMs;
# SM12x has a separate sparse MLA backend that the DSA trtllm path does not request.
_TRTLLM_GEN_CAPABILITIES = frozenset({(10, 0), (10, 3), (10, 7)})


def _reject_unsupported_sink_fp8_kv(
    view: Any, *, model_arch: str, capability: tuple[int, int]
) -> None:
    unsupported = []
    if capability not in _TRTLLM_GEN_CAPABILITIES:
        unsupported.append("SM{}{}".format(*capability))
    if (getattr(view, "dcp_size", 1) or 1) > 1:
        unsupported.append(f"dcp_size={view.dcp_size!r}")
    if view.enable_prefill_cp:
        unsupported.append("--enable-prefill-cp")
    if unsupported:
        raise ValueError(
            f"--kv-cache-dtype fp8_e4m3 for {model_arch} with learnable attention "
            "sinks is supported only on SM100, SM103 and SM107, where the TRT-LLM-gen "
            "sparse MLA kernel reads the FP8 cache, and without decode or prefill "
            "context parallelism. Got " + ", ".join(unsupported) + "."
        )


def _learnable_sink_dsa_backends(
    view: Any, *, model_arch: str, kv_cache_dtype: str, capability: tuple[int, int]
) -> dict:
    fp8_kv = kv_cache_dtype == "fp8_e4m3"
    if fp8_kv:
        _reject_unsupported_sink_fp8_kv(
            view, model_arch=model_arch, capability=capability
        )
    dcp = (getattr(view, "dcp_size", 1) or 1) > 1
    # Only TRT-LLM returns the LSE that DCP merges the sink through, and it is the
    # only sink backend that reads FP8 KV; flashmla_sparse decode reads it as bf16.
    trtllm_only = dcp or fp8_kv
    backend = "trtllm" if trtllm_only else "flashmla_sparse"
    allowed = ("trtllm",) if trtllm_only else ("flashmla_sparse", "trtllm")
    if dcp:
        condition = " under --dcp-size > 1"
    elif fp8_kv:
        condition = " with --kv-cache-dtype fp8_e4m3"
    else:
        condition = ""
    for field in ("dsa_prefill_backend", "dsa_decode_backend"):
        value = getattr(view, field)
        if value is not None and value not in allowed:
            option = "--" + field.replace("_", "-")
            raise ValueError(
                f"{model_arch} uses learnable attention sinks and requires "
                f"{option} in {allowed!r}{condition}; got {value!r}"
            )
    declared: Dict[str, Any] = {}
    if view.dsa_prefill_backend is None:
        declared["dsa_prefill_backend"] = backend
    if view.dsa_decode_backend is None:
        declared["dsa_decode_backend"] = backend
    prefill = declared.get("dsa_prefill_backend", view.dsa_prefill_backend)
    decode = declared.get("dsa_decode_backend", view.dsa_decode_backend)
    if "trtllm" in (prefill, decode) and capability not in _TRTLLM_GEN_CAPABILITIES:
        remedy = (
            "drop --dcp-size, since no other sink backend returns the LSE the DCP "
            "merge needs"
            if dcp
            else "use the default flashmla_sparse DSA backends"
        )
        raise ValueError(
            f"{model_arch} uses learnable attention sinks and resolved DSA backends "
            f"prefill={prefill}, decode={decode}{condition}, but the TRT-LLM-gen "
            "sparse MLA kernel runs only on SM100, SM103 and SM107. "
            f"Got SM{capability[0]}{capability[1]}; {remedy}."
        )
    logger.warning(
        "Set DSA backends for learnable attention sinks: "
        f"prefill={prefill}, decode={decode}."
    )
    return declared


@register_post_process
def _dsa_split_backend_resolution(view: Any) -> dict:
    """Resolve DSA split backends from KV-cache dtype and device capability.

    HiSparse settings take precedence when enabled.
    """
    from sglang.srt.configs.model_config import (
        dsa_shared_kv_providers,
        get_dsa_index_kpool,
        is_deepseek_dsa,
        is_kimi_k31,
    )

    hf_config = model_config_of(view).hf_config
    kimi_k31 = is_kimi_k31(hf_config)
    if hf_config.architectures[0] not in _DEEPSEEK_FAMILY_ARCHS and not kimi_k31:
        return {}
    if not is_deepseek_dsa(hf_config):
        return {}
    shared_kv = bool(dsa_shared_kv_providers(hf_config))
    if get_platform().is_npu:
        return {}
    if get_platform().is_xpu:
        declared: Dict[str, Any] = {}
        if view.dsa_prefill_backend is None:
            declared["dsa_prefill_backend"] = "intel_xpu"
        if view.dsa_decode_backend is None:
            declared["dsa_decode_backend"] = "intel_xpu"
        logger.warning(
            "Set DSA backends for XPU: prefill=%s, decode=%s, topk=%s.",
            declared.get("dsa_prefill_backend", view.dsa_prefill_backend),
            declared.get("dsa_decode_backend", view.dsa_decode_backend),
            declared.get("dsa_topk_backend", view.dsa_topk_backend),
        )
        return declared
    if get_platform().is_mlu:
        # MLU's unified attention backend owns both DSA phases and indexer selection.
        return {}

    import torch

    major, minor = torch.cuda.get_device_capability()
    if kimi_k31:
        return _kimi_k31_dsa_backends(view, capability=(major, minor))

    kv_cache_dtype = view.kv_cache_dtype
    user_set_prefill = view.dsa_prefill_backend is not None
    user_set_decode = view.dsa_decode_backend is not None
    declared: Dict[str, Any] = {}
    model_cfg = model_config_of(view)
    model_arch = hf_config.architectures[0]
    is_sm120_fp8_ds_mla = (
        model_arch in _SM120_FP8_DS_MLA_ARCHS
        and major == 12
        and kv_cache_dtype == "fp8_e4m3"
        and model_cfg.kv_lora_rank == 512
        and model_cfg.qk_rope_head_dim == 64
        and get_dsa_index_kpool(hf_config) <= 1
        and not getattr(view, "enable_unified_memory", False)
        and not get_platform().is_hip
    )

    hisparse_fp8_kpool = (
        view.enable_hisparse
        and kv_cache_dtype == "fp8_e4m3"
        and not get_platform().is_hip
        and get_dsa_index_kpool(hf_config) > 1
    )

    if getattr(hf_config, "learnable_sink", False):
        return _learnable_sink_dsa_backends(
            view,
            model_arch=model_arch,
            kv_cache_dtype=kv_cache_dtype,
            capability=(major, minor),
        )

    if is_sm120_fp8_ds_mla and not hisparse_fp8_kpool:
        backend = "flashinfer_sparse_mla"
        if not user_set_prefill:
            declared["dsa_prefill_backend"] = backend
        if not user_set_decode:
            declared["dsa_decode_backend"] = backend
        prefill = declared.get("dsa_prefill_backend", view.dsa_prefill_backend)
        decode = declared.get("dsa_decode_backend", view.dsa_decode_backend)
        _check_dsa_backend_constraints(
            kv_cache_dtype,
            prefill,
            decode,
            hip=get_platform().is_hip,
            dcp_size=getattr(view, "dcp_size", 1) or 1,
            disaggregation_mode=getattr(view, "disaggregation_mode", "null"),
            shared_kv=shared_kv,
            kv_lora_rank=model_cfg.kv_lora_rank,
            qk_rope_head_dim=model_cfg.qk_rope_head_dim,
        )
        logger.warning(
            "Set DSA backends for %s FP8 KV Cache on SM120/SM121: "
            "prefill=%s, decode=%s.",
            model_arch,
            prefill,
            decode,
        )
        return declared

    if view.enable_hisparse:
        from sglang.srt.arg_groups.hisparse_hook import _hisparse_default_backend

        # KPool appends tail columns that the packed-FP8 decode paths do not
        # consume. Use the raw-FP8 TileLang layout for both phases instead.
        backend = (
            "tilelang"
            if hisparse_fp8_kpool
            else _hisparse_default_backend(kv_cache_dtype)
        )
        if not user_set_prefill:
            declared["dsa_prefill_backend"] = backend
        if not user_set_decode:
            declared["dsa_decode_backend"] = backend
        prefill = declared.get("dsa_prefill_backend", view.dsa_prefill_backend)
        decode = declared.get("dsa_decode_backend", view.dsa_decode_backend)
        if hisparse_fp8_kpool and (prefill != "tilelang" or decode != "tilelang"):
            raise ValueError(
                "CUDA HiSparse with FP8 KV and index_kpool > 1 requires both DSA "
                "backends to be tilelang: packed-FP8 backends do not support KPool "
                "tail columns in this path. Use --dsa-prefill-backend tilelang "
                "--dsa-decode-backend tilelang; "
                f"got prefill={prefill!r}, decode={decode!r}."
            )
        # HiSparse also requires compatible KV layouts on both DSA backends.
        _check_dsa_backend_constraints(
            kv_cache_dtype,
            prefill,
            decode,
            hip=get_platform().is_hip,
            dcp_size=getattr(view, "dcp_size", 1) or 1,
            disaggregation_mode=getattr(view, "disaggregation_mode", "null"),
            shared_kv=shared_kv,
            kv_lora_rank=model_config_of(view).kv_lora_rank,
            qk_rope_head_dim=model_config_of(view).qk_rope_head_dim,
        )
        logger.warning(
            f"HiSparse enabled ({kv_cache_dtype}): using DSA backends "
            f"prefill={prefill}, decode={decode}."
        )
        return declared

    if get_platform().is_hip:
        if not user_set_prefill:
            declared["dsa_prefill_backend"] = "triton"
        if not user_set_decode:
            declared["dsa_decode_backend"] = "triton"
    elif kv_cache_dtype == "fp8_e4m3":
        # Blackwell FP8 defaults to trtllm; Hopper FP8 to flashmla_kv.
        default = "trtllm" if major >= 10 else "flashmla_kv"
        if not user_set_prefill:
            declared["dsa_prefill_backend"] = default
        if not user_set_decode:
            declared["dsa_decode_backend"] = default
    else:
        # Set prefill/decode backends based on hardware architecture.
        if not user_set_prefill:
            declared["dsa_prefill_backend"] = "flashmla_sparse"
        if not user_set_decode:
            declared["dsa_decode_backend"] = "trtllm" if major >= 10 else "fa3"

    prefill = declared.get("dsa_prefill_backend", view.dsa_prefill_backend)
    decode = declared.get("dsa_decode_backend", view.dsa_decode_backend)
    _check_dsa_backend_constraints(
        kv_cache_dtype,
        prefill,
        decode,
        hip=get_platform().is_hip,
        dcp_size=getattr(view, "dcp_size", 1) or 1,
        disaggregation_mode=getattr(view, "disaggregation_mode", "null"),
        shared_kv=shared_kv,
        kv_lora_rank=model_config_of(view).kv_lora_rank,
        qk_rope_head_dim=model_config_of(view).qk_rope_head_dim,
    )
    logger.warning(
        f"Set DSA backends for {kv_cache_dtype} KV Cache: "
        f"prefill={prefill}, decode={decode}."
    )
    return declared


def _pin_dsa_backends(
    view: Any, backend: str, mismatch_error: Callable[[str, str], str]
) -> Dict[str, Any]:
    declared: Dict[str, Any] = {}
    for field in ("dsa_prefill_backend", "dsa_decode_backend"):
        value = getattr(view, field)
        if value is None:
            declared[field] = backend
        elif value != backend:
            option = "--" + field.replace("_", "-")
            raise ValueError(mismatch_error(option, value))
    return declared


_SM120_FP8_DS_MLA_ARCHS = frozenset(
    {
        "GlmMoeDsaForCausalLM",
        "GlmMoeDsaForCausalLMNextN",
        "Glm5NextForConditionalGeneration",
        "Glm5NextForConditionalGenerationNextN",
        "DeepseekV32ForCausalLM",
        "DeepseekV3ForCausalLMNextN",
    }
)

# Matches the reference fp8_ds_mla cache; trtllm's 576 B layout does not.
_KIMI_K31_DSA_BACKEND = "flashmla_kv"
_KIMI_K31_DSA_BACKENDS = (
    "flashmla_kv",
    "flashinfer_sparse_mla",
    "trtllm",
    "prims_ts",
)
# ROCm: the Triton kernels dequantize the same fp8_ds_mla rows and run BF16 dots.
_KIMI_K31_DSA_BACKEND_HIP = "triton"


def _kimi_k31_default_dsa_backend(
    view: Any, *, capability: Optional[tuple[int, int]] = None
) -> str:
    # HiSparse and the unified memory pool admit only flashmla_kv among the
    # SM90/SM100 K3.1 backends (the unified pages hold block-scaled FP8 rows
    # interleaved across layers). On SM120/SM121 flash_mla is unavailable and
    # flashinfer_sparse_mla reads the same 656-byte fp8_ds_mla layout.
    platform = get_platform()
    if capability is None and platform.is_cuda and not platform.is_hip:
        import torch

        capability = torch.cuda.get_device_capability()
    if (
        not getattr(view, "enable_unified_memory", False)
        and not platform.is_hip
        and capability is not None
        and capability[0] == 12
    ):
        return "flashinfer_sparse_mla"
    if (
        not view.enable_hisparse
        and not getattr(view, "enable_unified_memory", False)
        and platform.is_sm100
        and platform.device_sm in (100, 103, 107)
    ):
        return "prims_ts"
    return _KIMI_K31_DSA_BACKEND


def _kimi_k31_kv_cache_dtype(view: Any) -> dict:
    if view.kv_cache_dtype not in ("auto", "fp8_e4m3"):
        raise ValueError(
            "Kimi-K3.1 requires --kv-cache-dtype fp8_e4m3 (the reference "
            f"fp8_ds_mla format); got {view.kv_cache_dtype!r}."
        )
    if view.kv_cache_dtype != "fp8_e4m3":
        logger.warning("Setting KV cache dtype to fp8_e4m3 for Kimi-K3.1.")
        return {"kv_cache_dtype": "fp8_e4m3"}
    return {}


def _kimi_k31_dsa_backends(
    view: Any, *, capability: Optional[tuple[int, int]] = None
) -> dict:
    platform = get_platform()
    if platform.is_hip:
        if view.enable_hisparse:
            raise ValueError(
                "Kimi-K3.1 does not support --enable-hisparse on ROCm yet."
            )
        backend = _KIMI_K31_DSA_BACKEND_HIP
        return _pin_dsa_backends(
            view,
            backend,
            lambda option, value: (
                f"Kimi-K3.1 requires {option} {backend!r} on ROCm; got {value!r}."
            ),
        )
    if capability is None and platform.is_cuda:
        import torch

        capability = torch.cuda.get_device_capability()
    is_sm120 = capability is not None and capability[0] == 12
    prefill_allowed = (
        _KIMI_K31_DSA_BACKENDS + ("triton_sparse_mla",)
        if is_sm120
        else _KIMI_K31_DSA_BACKENDS
    )
    fields = ("dsa_prefill_backend", "dsa_decode_backend")
    for field in fields:
        value = getattr(view, field)
        allowed = (
            prefill_allowed
            if field == "dsa_prefill_backend"
            else _KIMI_K31_DSA_BACKENDS
        )
        if value is not None and value not in allowed:
            option = "--" + field.replace("_", "-")
            raise ValueError(
                f"Kimi-K3.1 supports {option} {' / '.join(allowed)}; got {value!r}."
            )
    default_backend = _kimi_k31_default_dsa_backend(view, capability=capability)
    prefill = view.dsa_prefill_backend
    decode = view.dsa_decode_backend
    if prefill == "triton_sparse_mla":
        if decode is None:
            decode = "flashinfer_sparse_mla"
        elif decode != "flashinfer_sparse_mla":
            raise ValueError(
                "Kimi-K3.1 --dsa-prefill-backend 'triton_sparse_mla' requires "
                "--dsa-decode-backend 'flashinfer_sparse_mla'; "
                f"got {decode!r}."
            )
    else:
        # Both phases read one KV pool (and PD peers exchange it), so an unset
        # phase follows the set one.
        chosen = {prefill, decode} - {None}
        if len(chosen) > 1:
            raise ValueError(
                "Kimi-K3.1 needs the same --dsa-prefill-backend and "
                "--dsa-decode-backend (flashmla_kv / flashinfer_sparse_mla and "
                "trtllm / prims_ts use different KV layouts); "
                f"got {view.dsa_prefill_backend!r} and {view.dsa_decode_backend!r}."
            )
        backend = chosen.pop() if chosen else default_backend
        prefill = decode = backend
    if decode in ("trtllm", "prims_ts"):
        logger.warning(
            f"Kimi-K3.1 {decode} DSA uses FP8 q and an unscaled FP8 KV cache, not "
            "the reference fp8_ds_mla numerics. PD prefill and decode servers must "
            "both use a raw-FP8-KV backend (trtllm or prims_ts)."
        )
    if view.enable_hisparse and (
        prefill not in (_KIMI_K31_DSA_BACKEND, "flashinfer_sparse_mla")
        or decode != prefill
    ):
        # The HiSparse FP8 backend allow-list (hisparse_hook) admits
        # flashmla_kv and flashinfer_sparse_mla among the K3.1 backends.
        raise ValueError(
            "Kimi-K3.1 HiSparse requires DSA backend "
            f"{_KIMI_K31_DSA_BACKEND!r} (or 'flashinfer_sparse_mla' on SM120/SM121); "
            f"got prefill={prefill!r}, decode={decode!r}."
        )
    declared = {}
    if view.dsa_prefill_backend is None:
        declared["dsa_prefill_backend"] = prefill
    if view.dsa_decode_backend is None:
        declared["dsa_decode_backend"] = decode
    logger.warning(
        "Set DSA backends for Kimi-K3.1: prefill=%s, decode=%s.", prefill, decode
    )
    return declared


# Keep in sync with the DeepSeek family list on _deepseek_family_overrides.
_DEEPSEEK_FAMILY_ARCHS = frozenset(
    {
        "DeepseekV3ForCausalLM",
        "DeepseekV32ForCausalLM",
        "KimiK25ForConditionalGeneration",
        "MistralLarge3ForCausalLM",
        "MistralLarge4ForCausalLM",
        "PixtralForConditionalGeneration",
        "GlmMoeDsaForCausalLM",
        "Glm5NextForConditionalGeneration",
        "HYV4ForCausalLM",
        "HYV4ForCausalLMNextN",
        "HYV4VLForConditionalGeneration",
        "HYV4FlashForConditionalGeneration",
        "LongcatFlashForCausalLM",
        "LongcatFlashForCausalLMNextN",
        "Dots3NoteForCausalLM",
        "Xing4_0ForCausalLM",
        "KimiK31ForConditionalGeneration",
        "GigaChat4ForCausalLM",
        "GigaChat4ForCausalLMNextN",
    }
)


@register_post_process
def _deepseek_moe_quant_resolution(view: Any) -> dict:
    """Resolve DeepSeek MoE quantization after DSA has read the input quantization."""
    hf_config = model_config_of(view).hf_config
    model_arch = hf_config.architectures[0]
    if model_arch not in _DEEPSEEK_FAMILY_ARCHS:
        return {}
    overrides: Dict[str, Any] = {}
    if get_platform().is_sm100:
        quant_method = get_quantization_config(hf_config)
        quant_cfg = getattr(hf_config, "quantization_config", None) or {}
        config_groups = quant_cfg.get("config_groups", {})
        group0 = config_groups.get("group_0", {})
        weights_cfg = group0.get("weights", {})
        # this also apply to kimi k2.5
        # since it follow the compressed tensor int4 recipe
        # but not kimi k2 instruct or 0905 instruct.
        is_kimi_k2_k25_thinking_int4 = (
            quant_method == "compressed-tensors"
            and weights_cfg.get("num_bits") == 4
            and weights_cfg.get("group_size") == 32
            and weights_cfg.get("strategy") == "group"
            and weights_cfg.get("type") == "int"
        )
        quantization = view.quantization
        if quantization is None and not view._quantization_explicitly_unset:
            # DeepSeek V3/R1 uses native FP8 MoE experts without
            # declaring it in quantization_config.  However, other
            # models that share the same architecture class (e.g.
            # Moonlight-16B-A3B) are purely BF16.  Check the actual
            # safetensors header instead of assuming FP8 by arch name.
            if quant_method is None and model_arch in ["DeepseekV3ForCausalLM"]:
                from sglang.srt.configs.quant_utils import has_fp8_weights_in_checkpoint

                if has_fp8_weights_in_checkpoint(view.model_path):
                    overrides["quantization"] = quantization = "fp8"
                    logger.info(
                        "Detected FP8 expert weights in checkpoint, "
                        "default to fp8 for DeepSeek on sm100"
                    )
                else:
                    logger.info(
                        "No FP8 expert weights found in checkpoint, "
                        "keeping bf16 for DeepSeek-arch model on sm100"
                    )
            else:
                quantization = quant_method
                if quant_method not in LOADER_RESOLVED_QUANT_METHODS:
                    overrides["quantization"] = quant_method
        if (
            view.moe_a2a_backend == "none"
            and view.moe_runner_backend == "auto"
            # LongCat top-k spans the zero-expert logits, which trtllm-gen's
            # fused routing cannot see.
            and not model_arch.startswith("LongcatFlash")
            and (
                quantization
                in ["fp8", "modelopt_fp8", "modelopt_fp4", "modelopt_mixed"]
                or is_kimi_k2_k25_thinking_int4
                or quantization is None
            )
        ):
            overrides["moe_runner_backend"] = "flashinfer_trtllm"
            if is_kimi_k2_k25_thinking_int4:
                logger.info(
                    "Use flashinfer_trtllm as MoE runner backend on Blackwell for Kimi K2 / K2.5 thinking int4"
                )
            else:
                logger.info(
                    "Use flashinfer_trtllm as MoE runner backend on sm100 for DeepseekV3ForCausalLM"
                )
        if (
            model_arch in ["LongcatFlashForCausalLM", "LongcatFlashForCausalLMNextN"]
            and view.fp8_gemm_runner_backend == "auto"
            and quantization in ["fp8", "modelopt_fp8"]
            and quant_cfg.get("scale_fmt", None) != "ue8m0"
        ):
            overrides["fp8_gemm_runner_backend"] = "flashinfer_trtllm"
            logger.info(
                "Use flashinfer_trtllm as FP8 GEMM backend on Blackwell for LongCat FP8 "
                "checkpoint with non-ue8m0 scales"
            )
    return overrides


@register_post_process
def _deepseek_spec_moe_resolution(view: Any) -> dict:
    """Resolve HIP draft MoE backends after quantization and before A2A adjusts EP size."""

    hf_config = model_config_of(view).hf_config
    model_arch = hf_config.architectures[0]
    if model_arch not in _DEEPSEEK_FAMILY_ARCHS:
        return {}
    if not get_platform().is_hip:
        return {}
    if not (
        view.quantization == "modelopt_fp4"
        and view.speculative_algorithm == "EAGLE"
        and (
            view.speculative_moe_runner_backend is None
            or view.speculative_moe_a2a_backend is None
        )
    ):
        return {}
    if envs.SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE.get():
        logger.info(
            "Use deep_gemm moe runner and deepep a2a backend for bf16 nextn layer in deepseek fp4 checkpoint."
        )
        # Validate usage of ep
        if view.ep_size == 1:
            raise ValueError(
                "Invalid configuration: 'deep_gemm' speculative MoE runner backend with "
                "'deepep' a2a backend requires expert parallelism (ep_size > 1). "
                f"Current ep_size is {view.ep_size}. "
                "Please set --ep-size > 1 (e.g., --ep-size 8) to use this configuration, "
                "or change --speculative-moe-a2a-backend to 'none' if expert parallelism is not available."
            )
        return {
            "speculative_moe_runner_backend": "deep_gemm",
            "speculative_moe_a2a_backend": "deepep",
        }
    logger.info(
        "Use triton fused moe by default for bf16 nextn layer in deepseek fp4 checkpoint."
    )
    return {
        "speculative_moe_runner_backend": "triton",
        "speculative_moe_a2a_backend": "none",
    }


@register_post_process
def _deepseek_v4_kv_cache_dtype(view: Any) -> dict:
    """Slot pass in the DeepSeek V4 hook: default the kv-cache dtype to FP8
    (bfloat16 on NPU, where the pool geometry differs) and validate the
    result. The NPU split-backend writes stay in the hook."""
    hf_config = model_config_of(view).hf_config
    model_arch = hf_config.architectures[0]
    if model_arch != "DeepseekV4ForCausalLM":
        return {}

    kv_cache_dtype = view.kv_cache_dtype
    if kv_cache_dtype == "auto":
        kv_cache_dtype = "fp8_e4m3"
        logger.warning(f"Setting KV cache dtype to {kv_cache_dtype} for {model_arch}.")
    if view.device == "npu":
        kv_cache_dtype = "bfloat16"
    assert kv_cache_dtype in [
        "fp8_e4m3",
        "bfloat16",
    ], f"{kv_cache_dtype} is not supported for {model_arch}"
    if kv_cache_dtype != view.kv_cache_dtype:
        return {"kv_cache_dtype": kv_cache_dtype}
    return {}


@register_post_process
def _sparse_head_overlap_disable(view: Any) -> dict:

    if envs.SGLANG_EMBEDDINGS_SPARSE_HEAD.is_set():
        logger.warning(
            "Overlap scheduler is disabled when using sparse head for embedding model."
        )
        return {"disable_overlap_schedule": True}
    return {}


# Architectures with explicit FlashInfer AllReduce Fusion support. Keep in
# sync with the model-side fusion implementations.
_FLASHINFER_ALLREDUCE_FUSION_ARCHS = frozenset(
    {
        "DeepseekV3ForCausalLM",
        "DeepseekV32ForCausalLM",
        "DeepseekV4ForCausalLM",
        "GptOssForCausalLM",
        "GlmMoeDsaForCausalLM",
        "Glm4MoeForCausalLM",
        "Glm4MoeLiteForCausalLM",
        "MistralLarge3ForCausalLM",
        "Qwen3MoeForCausalLM",
        "Qwen3VLMoeForConditionalGeneration",
        "Qwen3NextForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "KimiK25ForConditionalGeneration",
        "KimiK3ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "InternS2PreviewForConditionalGeneration",
        "Qwen3_5ForConditionalGeneration",
        "NemotronHForCausalLM",
        "NemotronHPuzzleForCausalLM",
        "NemotronH_Nano_Omni_Reasoning_V3",
        "NemotronH_Omni_Reasoning_V3",
        "Xing4_0ForCausalLM",
    }
)


@register_post_process
def _flashinfer_allreduce_fusion_auto_enable(view: Any) -> dict:
    """Enable supported FlashInfer AllReduce fusion after CP and A2A resolution."""
    from sglang.srt.configs.model_config import is_mistral_large_4

    model_config = model_config_of(view)
    hf_config = model_config.hf_config
    model_arch = hf_config.architectures[0]
    is_mimo = model_arch in ("MiMoV2ForCausalLM", "MiMoV2FlashForCausalLM")
    if is_mimo:
        import torch

        from sglang.srt.layers.flashinfer_mnnvl_cutedsl import SUPPORTED_TP_SIZES

        if not (
            get_platform().is_sm100
            and model_config.dtype == torch.bfloat16
            and view.tp_size in SUPPORTED_TP_SIZES
            and view.attn_cp_size == 1
            and not view.encoder_only
        ):
            return {}
    # V4.1 TP4 uses the custom push plane for decode and fused MoE finalize.
    prefer_custom_dsv41 = (
        getattr(hf_config, "model_type", None) == "deepseek_v41"
        and getattr(hf_config, "hidden_size", None) == 5120
        and get_platform().is_blackwell
        and view.tp_size == 4
        and view.nnodes == 1
        and not view.disable_custom_all_reduce
    )
    if (
        view.flashinfer_allreduce_fusion_backend is None
        and (
            is_mimo
            or model_arch in _FLASHINFER_ALLREDUCE_FUSION_ARCHS
            or is_mistral_large_4(hf_config)
        )
        and not prefer_custom_dsv41
        # SM90 is left out: on H200 the custom all-reduce plus fused add-RMSNorm
        # was as fast or faster for the MoE models measured; opt in via the flag.
        and get_platform().is_sm100
        and view.tp_size > 1
        and not attn_dp_enabled_of(view)
        and view.moe_a2a_backend == "none"
    ):
        if is_confidential_compute():
            # mnnvl, cutedsl and multi-node fusion need NVLink multicast, which
            # Confidential Computing does not provide.
            if is_mimo or view.nnodes > 1:
                return {}
            backend = "trtllm"
        else:
            backend = "cutedsl" if is_mimo else "auto"
        logger.info(
            "Auto-enabling FlashInfer AllReduce Fusion (%s) for %s", backend, model_arch
        )
        return {"flashinfer_allreduce_fusion_backend": backend}
    return {}


@register_post_process
def _enforce_disable_allreduce_fusion(view: Any) -> dict:
    """Slot pass right after the auto-enable: the user's enforce-disable
    switch wins over every model-specific adjustment."""
    if view.enforce_disable_flashinfer_allreduce_fusion:
        logger.info(
            "FlashInfer allreduce fusion is forcibly disabled "
            "via --enforce-disable-flashinfer-allreduce-fusion."
        )
        return {"flashinfer_allreduce_fusion_backend": None}
    return {}


@register_post_process
def _sampling_backend_default(view: Any) -> dict:
    if view.sampling_backend is None:
        return {
            "sampling_backend": (
                "flashinfer" if get_platform().has_flashinfer else "pytorch"
            )
        }
    return {}


@register_post_process
def _deterministic_sampling_backend(view: Any) -> dict:
    if view.enable_deterministic_inference and view.sampling_backend != "ascend":
        logger.warning(
            "Sampling backend is set to pytorch for deterministic inference."
        )
        return {"sampling_backend": "pytorch"}
    return {}


def _deterministic_is_deepseek_model(view: Any) -> bool:
    """Check the model architecture for deterministic DeepSeek backend selection."""
    from sglang.srt.connector import ConnectorType
    from sglang.srt.utils.common import parse_connector_type

    if parse_connector_type(view.model_path) == ConnectorType.INSTANCE:
        return False
    try:
        hf_config = model_config_of(view).hf_config
        return hf_config.architectures[0] in [
            "DeepseekV2ForCausalLM",
            "DeepseekV3ForCausalLM",
            "DeepseekV32ForCausalLM",
            "MistralLarge3ForCausalLM",
            "MistralLarge4ForCausalLM",
            "PixtralForConditionalGeneration",
            "GlmMoeDsaForCausalLM",
            "Glm4MoeLiteForCausalLM",
            "Xing4_0ForCausalLM",
        ]
    except Exception:
        return False


def _deterministic_intel_xpu_serves_model(view: Any) -> bool:
    """Whether the intel_xpu kernels serve this config (see
    `intel_xpu_serves_model`). MLA, speculative decoding and configs that cannot
    be read take triton, as the non-deterministic default does."""
    from sglang.srt.connector import ConnectorType
    from sglang.srt.utils.common import parse_connector_type

    if use_mla_backend(view) or view.speculative_algorithm is not None:
        return False
    if parse_connector_type(view.model_path) == ConnectorType.INSTANCE:
        return False
    try:
        return intel_xpu_serves_model(view, model_config_of(view))
    except Exception:
        return False


def _deterministic_flashinfer_serves_head_dims(view: Any) -> bool:
    """Whether flashinfer's FA2 prefill handles the model's head dims (see
    `flashinfer_fa2_serves_head_dims`). Unknown configs keep flashinfer."""
    from sglang.srt.configs.model_config import AttentionArch
    from sglang.srt.connector import ConnectorType
    from sglang.srt.utils.common import parse_connector_type

    if parse_connector_type(view.model_path) == ConnectorType.INSTANCE:
        return True
    try:
        model_config = model_config_of(view)
    except Exception:
        return True
    # MLA head_dim/swa_head_dim are placeholders (e.g. 72 for Kimi-Linear),
    # not the dims the MLA prefill kernel runs with.
    if model_config.attention_arch == AttentionArch.MLA:
        return True
    return flashinfer_fa2_serves_head_dims(model_config)


@register_post_process
def _deterministic_allreduce_fusion_disable(view: Any) -> dict:
    if (
        view.enable_deterministic_inference
        and view.flashinfer_allreduce_fusion_backend is not None
    ):
        logger.warning(
            "Disable --flashinfer-allreduce-fusion-backend because deterministic inference is enabled."
        )
        return {"flashinfer_allreduce_fusion_backend": None}
    return {}


_FLASHINFER_BI_MOE_UNSUPPORTED_ARCHS = frozenset(
    {
        # InklingMoE._forward_routed bypasses FusedMoE.forward for unquantized
        # BF16 experts and passes experts.w13_weight straight to moe_tp_forward,
        # which expects checkpoint row order rather than BI's 8-row interleave.
        "InklingForConditionalGeneration",
        "InklingForConditionalGenerationMTP",
        # Inkling2 uses Inkling2Experts rather than FusedMoE.
        *INKLING2_ARCHS,
    }
)


def _lora_targets_moe_experts(view: Any) -> bool:
    if not (view.enable_lora or (view.enable_lora is None and view.lora_paths)):
        return False
    from sglang.srt.arg_groups.lora_hook import resolve_lora_targets

    return bool(
        resolve_lora_targets(view)
        & {"all", "gate_up_proj", "down_proj", "w1", "w2", "w3"}
    )


def _flashinfer_bi_moe_unsupported_arch(view: Any) -> Optional[str]:
    from sglang.srt.connector import ConnectorType
    from sglang.srt.utils.common import parse_connector_type

    if parse_connector_type(view.model_path) == ConnectorType.INSTANCE:
        return None
    try:
        architectures = model_config_of(view).hf_config.architectures or ()
    except Exception:
        return None
    for arch in architectures:
        if arch in _FLASHINFER_BI_MOE_UNSUPPORTED_ARCHS:
            return arch
    return None


def _flashinfer_bi_moe_platform_reason(
    effective_quant: Optional[str] = None,
) -> Optional[str]:
    from sglang.srt.batch_invariant_ops.flashinfer_support import (
        flashinfer_bi_moe_bf16_sm_supported,
        has_flashinfer_bi_moe_bf16,
        has_flashinfer_bi_moe_quant,
    )

    platform = get_platform()
    if not platform.is_sm100:
        return "requires an SM100 / SM103 / SM107 CUDA device"
    if not platform.has_flashinfer or not has_flashinfer_bi_moe_bf16():
        return "FlashInfer batch-invariant BF16 MoE is unavailable"
    if effective_quant is not None and not has_flashinfer_bi_moe_quant():
        return "FlashInfer quantized batch-invariant MoE (>= 0.7.8) is unavailable"
    device_sm = platform.device_sm
    if 100 <= device_sm < 110 and not flashinfer_bi_moe_bf16_sm_supported(device_sm):
        return f"compute capability sm{device_sm} is not supported by BatchInvariantBf16Config"
    return None


def _effective_moe_quantization(view: Any) -> Optional[str]:
    """Effective checkpoint/CLI quantization method for MoE backend gating."""
    from sglang.srt.connector import ConnectorType
    from sglang.srt.utils.common import parse_connector_type

    is_instance = parse_connector_type(view.model_path) == ConnectorType.INSTANCE
    quant = view.quantization
    if quant is None and not is_instance:
        try:
            quant = model_config_of(view).quantization
        except Exception:
            quant = None
    if quant == "compressed-tensors" and not is_instance:
        try:
            mc = model_config_of(view)
        except Exception:
            return quant
        from sglang.srt.arg_groups.model_override_base import _is_mxfp4_pack_quantized

        archs = mc.hf_config.architectures or ()
        expert_layout = str(mc.hf_quant_config.get("expert_layout") or "").lower()
        if (
            _is_mxfp4_pack_quantized(mc.hf_config)
            and expert_layout != "split"
            and not any(a.startswith(("HYV4", "GraniteMoe")) for a in archs)
        ):
            return "mxfp4"
    return quant


def _has_mixed_fp4_experts(view: Any) -> bool:
    from sglang.srt.connector import ConnectorType
    from sglang.srt.utils.common import parse_connector_type

    if parse_connector_type(view.model_path) == ConnectorType.INSTANCE:
        return False
    try:
        return bool(model_config_of(view).is_fp4_experts)
    except Exception:
        return False


_SUPPORTED_BI_MOE_QUANTIZATIONS: tuple[Optional[str], ...] = (
    None,
    "fp8",
    "mxfp8",
    "modelopt_fp8",
    "modelopt_fp4",
    "mxfp4",
)

# Under --moe-runner-backend auto, enable FlashInfer BI only where it wins or is
# the sole batch-invariant CUDA runner (BF16, 128x128 block FP8, MXFP8, NVFP4).
# Per-tensor FP8 (fp8 / modelopt_fp8) and MXFP4 stay on Triton det / their
# configured runner unless --moe-runner-backend flashinfer_batch_invariant is
# passed explicitly.
_AUTO_BI_MOE_QUANTIZATIONS: tuple[Optional[str], ...] = (
    None,
    "fp8",
    "mxfp8",
    "modelopt_fp4",
)


def _block_fp8_tp_shard_aligned(
    view: Any, model_config: Any, block_size: list[int] | tuple[int, int]
) -> bool:
    from sglang.srt.runtime_context import moe_tp_size_of

    block_n, block_k = int(block_size[0]), int(block_size[1])
    moe_tp = max(1, int(moe_tp_size_of(view)))
    cfg_vars = vars(model_config.hf_text_config)
    moe_inter = None
    for key in ("moe_intermediate_size", "ffn_dim", "intermediate_size"):
        val = cfg_vars.get(key)
        if val is not None:
            moe_inter = val
            break
    if moe_inter is None:
        return True
    inter_list = moe_inter if isinstance(moe_inter, (list, tuple)) else (moe_inter,)
    for inter in inter_list:
        if not isinstance(inter, int) or inter <= 0:
            continue
        if inter % moe_tp != 0:
            return False
        shard = inter // moe_tp
        if shard % block_n != 0 or (moe_tp > 1 and shard % block_k != 0):
            return False
    return True


def _is_auto_bi_moe_candidate_model(view: Any) -> bool:
    import torch

    from sglang.srt.arg_groups.lora_hook import _has_routed_experts
    from sglang.srt.connector import ConnectorType
    from sglang.srt.utils.common import parse_connector_type

    effective_quant = _effective_moe_quantization(view)
    if effective_quant not in _AUTO_BI_MOE_QUANTIZATIONS:
        return False
    if parse_connector_type(view.model_path) == ConnectorType.INSTANCE:
        return False
    try:
        model_config = model_config_of(view)
    except Exception:
        return False
    if model_config.is_fp4_experts:
        return False
    if not _has_routed_experts(model_config):
        return False
    if model_config.dtype != torch.bfloat16:
        return False
    if effective_quant == "fp8":
        qcfg = model_config.hf_quant_config
        wbs = qcfg.get("weight_block_size")
        is_mxfp8_ckpt = bool(qcfg.get("use_mxfp8")) or qcfg.get("scale_fmt") == "ue8m0"
        if is_mxfp8_ckpt:
            return True
        if wbs not in ([128, 128], (128, 128)):
            return False
        if not _block_fp8_tp_shard_aligned(view, model_config, wbs):
            return False
    return True


def _needs_triton_det_fp8_fallback(view: Any) -> bool:
    from sglang.srt.arg_groups.lora_hook import _has_routed_experts
    from sglang.srt.connector import ConnectorType
    from sglang.srt.utils.common import parse_connector_type

    effective_quant = _effective_moe_quantization(view)
    if effective_quant not in ("fp8", "modelopt_fp8"):
        return False
    if parse_connector_type(view.model_path) == ConnectorType.INSTANCE:
        return False
    try:
        mc = model_config_of(view)
    except Exception:
        return False
    if mc.is_fp4_experts or not _has_routed_experts(mc):
        return False
    if effective_quant == "modelopt_fp8":
        return True
    qcfg = mc.hf_quant_config
    if qcfg.get("quant_method") != "fp8":
        return False
    if qcfg.get("use_mxfp8") or qcfg.get("scale_fmt") == "ue8m0":
        return False
    wbs = qcfg.get("weight_block_size")
    if wbs is None:
        return qcfg.get("activation_scheme") == "static"
    if wbs in ([128, 128], (128, 128)):
        return not _block_fp8_tp_shard_aligned(view, mc, wbs)
    return False


@register_post_process
def _deterministic_moe_runner_backend(view: Any) -> dict:
    if not view.enable_deterministic_inference:
        return {}

    effective_quant = _effective_moe_quantization(view)

    # FlashInfer's TRT-LLM MoE has no batch-invariance contract.
    if effective_quant is None and view.moe_runner_backend == "flashinfer_trtllm":
        if record_of(view).moe_runner_backend != "auto":
            raise ValueError(
                "--moe-runner-backend flashinfer_trtllm is batch-size dependent for "
                "BF16 MoE and cannot be combined with --enable-deterministic-inference."
            )

    if record_of(view).moe_runner_backend != "auto" or view.moe_runner_backend not in (
        "auto",
        "flashinfer_trtllm",
    ):
        return {}

    if (
        envs.SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS.get()
        and view.rl_on_policy_target is None
        and effective_quant in _AUTO_BI_MOE_QUANTIZATIONS
        and view.moe_a2a_backend == "none"
        and view.ep_size == 1
        and not view.enable_eplb
        and _flashinfer_bi_moe_platform_reason(effective_quant) is None
        and _flashinfer_bi_moe_unsupported_arch(view) is None
        and not _lora_targets_moe_experts(view)
        and _is_auto_bi_moe_candidate_model(view)
    ):
        logger.info(
            "Use flashinfer_batch_invariant as MoE runner backend for %s MoE "
            "under deterministic inference.",
            "BF16" if effective_quant is None else effective_quant,
        )
        return {"moe_runner_backend": "flashinfer_batch_invariant"}

    if view.moe_runner_backend == "flashinfer_trtllm" and (
        effective_quant is None or _needs_triton_det_fp8_fallback(view)
    ):
        logger.warning(
            "MoE runner backend is set to triton for %s MoE because "
            "deterministic inference is enabled.",
            "BF16" if effective_quant is None else effective_quant,
        )
        return {"moe_runner_backend": "triton"}
    return {}


@register_post_process
def _deterministic_rocm_rccl_check(view: Any) -> dict:
    # Deterministic TP on ROCm relies on the one-stage custom all-reduce; above two ranks
    # RCCL's results change with the batch, even with its algorithm and protocol pinned.
    if (
        view.enable_deterministic_inference
        and get_platform().is_hip
        and view.tp_size > 2
        and view.disable_custom_all_reduce
    ):
        raise ValueError(
            "--disable-custom-all-reduce cannot be combined with "
            "--enable-deterministic-inference on ROCm when --tp-size is above 2: "
            "the all-reduce would run through RCCL, which is not batch-invariant."
        )
    return {}


@register_post_process
def _deterministic_attention_backend(view: Any) -> dict:
    if not view.enable_deterministic_inference:
        return {}
    from sglang.srt.arg_groups.choices import DETERMINISTIC_ATTENTION_BACKEND_CHOICES

    # Views without the per-phase fields (e.g. partial views in tests) mean unset.
    prefill_backend = getattr(view, "prefill_attention_backend", None)
    decode_backend = getattr(view, "decode_attention_backend", None)

    decode_choices = list(DETERMINISTIC_ATTENTION_BACKEND_CHOICES)
    decode_note = ""
    if decode_backend == "aiter":
        # AITER paged decode reduces fixed 256-token KV partitions per request, so it is
        # batch-invariant (verified on gfx950). MLA decode is too with a fixed KV split
        # count, which the backend sets in deterministic mode; verified for the bf16
        # KV cache without decode context parallelism. Speculative decoding would run
        # AITER's unverified verify kernels.
        if (
            is_gfx95_supported()
            and (
                not use_mla_backend(view)
                or (
                    view.kv_cache_dtype in ("auto", "bf16", "bfloat16")
                    and view.dcp_size == 1
                )
            )
            and view.speculative_algorithm is None
        ):
            decode_choices.append("aiter")
        else:
            decode_note = (
                " (aiter decode is accepted only on gfx950, without speculative "
                "decoding, and for MLA models only with a bf16 KV cache and no "
                "--dcp-size)"
            )

    prefill_choices = list(DETERMINISTIC_ATTENTION_BACKEND_CHOICES)
    prefill_note = ""
    if prefill_backend == "aiter":
        # AITER batch prefill is batch-invariant when every call gets the same
        # max_seqlen_q (the backend fixes it) and every split of a prompt, at a chunk
        # end or a cached prefix, falls on its 128-row query tile (page size 128,
        # _deterministic_aiter_prefill_page_size). Verified on gfx950.
        # The fp8 KV-cache prefill kernel was not batch-invariant in the same tests.
        if (
            is_gfx95_supported()
            and not use_mla_backend(view)
            and view.speculative_algorithm is None
            and view.kv_cache_dtype in ("auto", "bf16", "bfloat16")
        ):
            prefill_choices.append("aiter")
        else:
            prefill_note = (
                " (aiter prefill is accepted only on gfx950, for non-MLA models, "
                "without speculative decoding and with a bf16 KV cache)"
            )

    # A per-phase backend overrides --attention-backend for its phase. Unset (None)
    # means the phase uses --attention-backend, which is checked below.
    for flag, backend, choices, note in (
        (
            "--prefill-attention-backend",
            prefill_backend,
            prefill_choices,
            prefill_note,
        ),
        (
            "--decode-attention-backend",
            decode_backend,
            decode_choices,
            decode_note,
        ),
    ):
        if backend is not None and backend not in choices:
            raise ValueError(
                f"Currently only {choices} attention backends are supported for deterministic inference, "
                f"but {flag} is '{backend}'{note}."
            )

    if view.attention_backend is None:
        # User didn't specify attention backend, fallback based on GPU architecture
        if get_platform().is_xpu:
            # fa3 and flashinfer have no XPU kernels, so the choice is intel_xpu
            # where its kernels serve the config and triton everywhere else. This
            # pass runs before _attention_backend_default, so the capability guard
            # has to be applied here too.
            backend = (
                "intel_xpu" if _deterministic_intel_xpu_serves_model(view) else "triton"
            )
        elif get_platform().is_hip:
            backend = "triton"
        elif get_platform().is_sm100 or get_platform().is_sm120:
            # Blackwell and newer architectures
            if _deterministic_is_deepseek_model(view):
                # fallback to triton for DeepSeek models because flashinfer
                # doesn't support deterministic inference for DeepSeek models yet
                backend = "triton"
            elif not _deterministic_flashinfer_serves_head_dims(view):
                # flashinfer prefills with FA2, which rejects these head dims.
                backend = "triton"
            else:
                # fallback to flashinfer on Blackwell for non-DeepSeek models
                backend = "flashinfer"
        else:
            # Hopper (SM90) and older architectures
            backend = "fa3"
        logger.warning(
            f"Attention backend not specified. Falling back to '{backend}' for deterministic inference. "
            f"You can explicitly set --attention-backend to one of {DETERMINISTIC_ATTENTION_BACKEND_CHOICES}."
        )
        return {"attention_backend": backend}
    elif view.attention_backend == "dsa":
        if not _deterministic_dsa_accepted(view):
            raise ValueError(
                "The dsa attention backend is supported for deterministic inference only "
                "on CUDA with --dsa-topk-backend sgl-kernel and FlashMLA DSA backends "
                "(prefill: flashmla_sparse/flashmla_kv/flashmla_auto, decode: "
                "flashmla_sparse/flashmla_kv), or for models with a pooled DSA indexer "
                "(index_kpool > 1, e.g. GLM-5.3-Flash) on gfx950 with "
                "--dsa-prefill-backend tilelang and --dsa-decode-backend tilelang, "
                "without speculative decoding."
            )
    elif view.attention_backend not in DETERMINISTIC_ATTENTION_BACKEND_CHOICES:
        # User explicitly specified an incompatible attention backend
        raise ValueError(
            f"Currently only {DETERMINISTIC_ATTENTION_BACKEND_CHOICES} attention backends are supported for deterministic inference, "
            f"but you explicitly specified '{view.attention_backend}'."
        )
    return {}


def _deterministic_dsa_accepted(view: Any) -> bool:
    if is_gfx95_supported():
        # Verified on gfx950 with GLM-5.3-Flash (MXFP4 checkpoint; DSA k-pool indexer) with
        # the TileLang prefill and decode kernels, with the radix cache off. The check is
        # about attention only; DSA models without the pooled indexer take another top-k
        # path, not verified.
        return (
            _dsa_index_kpool(view) > 1
            and view.dsa_prefill_backend == "tilelang"
            and view.dsa_decode_backend == "tilelang"
            and view.speculative_algorithm is None
        )
    if get_platform().is_cuda:
        return (
            view.dsa_prefill_backend
            in ("flashmla_sparse", "flashmla_kv", "flashmla_auto")
            and view.dsa_decode_backend in ("flashmla_sparse", "flashmla_kv")
            and view.dsa_topk_backend == "sgl-kernel"
            and (
                view.speculative_algorithm is None
                or view.speculative_dsa_topk_backend == "sgl-kernel"
            )
        )
    return False


def _dsa_index_kpool(view: Any) -> int:
    from sglang.srt.configs.model_config import get_dsa_index_kpool

    return get_dsa_index_kpool(model_config_of(view).hf_config)


@register_post_process
def _attention_backend_default(view: Any) -> dict:
    if view.prefill_attention_backend is not None and (
        view.prefill_attention_backend == view.decode_attention_backend
    ):  # override the default attention backend
        return {"attention_backend": view.prefill_attention_backend}
    if view.attention_backend is None:
        backend = get_default_attn_backend(
            view, use_mla_backend(view), model_config_of(view)
        )
        logger.info(
            f"Attention backend not specified. Use {backend} backend by default."
        )
        return {"attention_backend": backend}
    return {}


def _backend_snapped_page_size(
    view: Any, warn: Callable[[str], None] = lambda _: None
) -> Optional[int]:
    """The page size _mla_backend_page_constraints settles on for the chosen backends."""
    from sglang.srt.configs.model_config import is_deepseek_dsa

    page_size = view.page_size
    if (
        view.attention_backend == "flashmla"
        or view.decode_attention_backend == "flashmla"
    ):
        warn("FlashMLA only supports a page_size of 64, change page_size to 64.")
        page_size = 64
    if (
        view.attention_backend == "trtllm_mla"
        or view.decode_attention_backend == "trtllm_mla"
    ):
        if page_size not in [32, 64]:
            warn(
                f"TensorRT-LLM MLA only supports page_size of 32 or 64, changing page_size from {page_size} to 64."
            )
            page_size = 64
    if (
        view.attention_backend == "cutedsl_mla"
        or view.decode_attention_backend == "cutedsl_mla"
        or view.prefill_attention_backend == "cutedsl_mla"
    ):
        if page_size not in [32, 64]:
            warn(
                f"CuteDSL MLA only supports page_size of 32 or 64, changing page_size from {page_size} to 64."
            )
            page_size = 64
    if (
        view.attention_backend == "trtllm_mha"
        or view.decode_attention_backend == "trtllm_mha"
        or view.prefill_attention_backend == "trtllm_mha"
        or view.speculative_draft_attention_backend == "trtllm_mha"
    ):
        # 128 runs on trtllm-gen's dynamic tokens-per-page kernels (flashinfer
        # >= 0.6.12), which require GQA and equal QK/V head dims — validated at
        # TRTLLMHAAttnBackend init where the model config is known. A DSA
        # model keeps its 64 * index_kpool page; the backend reads it as
        # 64-token pages.
        if page_size not in [16, 32, 64, 128] and not (
            page_size is not None
            and page_size % 64 == 0
            and is_deepseek_dsa(model_config_of(view).hf_config)
        ):
            warn(
                f"TensorRT-LLM MHA only supports page_size of 16, 32, 64 or 128, changing page_size from {page_size} to 64."
            )
            page_size = 64
    if (
        view.attention_backend == "hpc_ops"
        or view.decode_attention_backend == "hpc_ops"
        or view.prefill_attention_backend == "hpc_ops"
    ):
        if page_size != 64:
            warn(
                f"HPC-Ops attention only supports a page_size of 64, changing page_size from {page_size} to 64."
            )
            page_size = 64
    return page_size


@register_post_process
def _mla_backend_page_constraints(view: Any) -> dict:
    """Resolve MLA/TRTLLM page-size constraints, chaining adjustments on the local value."""
    page_size = _backend_snapped_page_size(view, warn=logger.warning)
    if page_size != view.page_size:
        return {"page_size": page_size}
    return {}


@register_post_process
def _mla_kv_cache_dtype_checks(view: Any) -> dict:
    """Validate resolved KV-cache dtype for the TRTLLM MLA backend."""
    if (
        view.attention_backend == "trtllm_mla"
        or view.decode_attention_backend == "trtllm_mla"
    ):
        if not get_platform().is_blackwell:
            raise ValueError(
                "TRTLLM MLA backend is only supported on Blackwell GPUs (SM100/SM12x). Please use a different backend."
            )
        if view.kv_cache_dtype not in ["fp8_e4m3", "bf16", "auto"]:
            raise ValueError(
                "TensorRT-LLM MLA backend only supports kv-cache-dtype of fp8_e4m3, bf16, or auto."
            )
    return {}


@register_post_process
def _hisparse_validation(view: Any) -> dict:
    """Read-only validation pass: --enable-hisparse constraints (model class,
    radix cache, kv dtype, DSA backends) read the resolved values through the
    view."""
    from sglang.srt.arg_groups.hisparse_hook import validate_hisparse

    validate_hisparse(view)
    return {}


@register_post_process
def _cutedsl_prefill_backend_fill(view: Any) -> dict:
    """Validate decode-only CuteDSL MLA and default its prefill backend to trtllm_mla."""
    if not (
        view.attention_backend == "cutedsl_mla"
        or view.decode_attention_backend == "cutedsl_mla"
        or view.prefill_attention_backend == "cutedsl_mla"
    ):
        return {}
    assert view.prefill_attention_backend != "cutedsl_mla", (
        "CuteDSL MLA only supports decoding for now"
    )
    if not get_platform().is_sm100:
        raise ValueError(
            "CuteDSL MLA backend is only supported on Blackwell GPUs (SM100). Please use a different backend."
        )
    if view.kv_cache_dtype not in [
        "fp8_e4m3",
        "bf16",
        "bfloat16",
        "auto",
    ]:
        raise ValueError(
            "CuteDSL MLA backend only supports kv-cache-dtype of fp8_e4m3, bf16, or auto."
        )
    if view.prefill_attention_backend is None:
        return {"prefill_attention_backend": "trtllm_mla"}
    return {}


@register_post_process
def _attention_backend_fa3_fp8_fallback(view: Any) -> dict:
    if view.attention_backend == "fa3" and view.kv_cache_dtype == "fp8_e5m2":
        logger.warning(
            "FlashAttention3 only supports fp8_e4m3 if using FP8; "
            "Setting attention backend to triton."
        )
        return {"attention_backend": "triton"}
    return {}


@register_post_process
def _fa4_page_constraint(view: Any) -> dict:
    if (
        (
            view.attention_backend == "fa4"
            or view.decode_attention_backend == "fa4"
            or view.prefill_attention_backend == "fa4"
        )
        and not use_mla_backend(view)
        and get_platform().is_sm100
        # EAGLE topk>1 spec runs the two-pass page-tree cascade, which the FA4
        # CUTLASS kernel aborts on at page_size>1. That path only works at
        # page_size==1, so skip the 128 auto-force for it and keep the default.
        and (view.speculative_eagle_topk or 0) <= 1
    ):
        if (
            "DiffusionGemmaForBlockDiffusion"
            in model_config_of(view).hf_config.architectures
        ):
            return {"page_size": 1}
        logger.warning(
            f"FA4 backend only supports page size 128 for non-MLA model architectures, changing page_size from {view.page_size} to 128."
        )
        return {"page_size": 128}
    return {}


@register_post_process
def _attention_backend_platform_fallbacks(view: Any) -> dict:
    if (
        view.attention_backend == "intel_amx"
        and view.device == "cpu"
        and not get_platform().has_amx
    ):
        logger.warning(
            "The current platform does not support Intel AMX, will fallback to torch_native backend."
        )
        return {"attention_backend": "torch_native"}
    if (
        view.attention_backend == "intel_xpu"
        and view.device == "xpu"
        and not xpu_has_xmx_support()
    ):
        logger.warning(
            "The current platform does not support Intel XMX, will fallback to triton backend."
        )
        return {"attention_backend": "triton"}
    return {}


@register_post_process
def _hybrid_swa_memory_backend_disable(view: Any) -> dict:
    if view.disable_hybrid_swa_memory:
        return {}
    from sglang.srt.configs.model_config import is_layer_types_hybrid_swa_model

    model_config = model_config_of(view)
    architectures = model_config.hf_config.architectures
    if not is_layer_types_hybrid_swa_model(architectures, model_config.hf_text_config):
        return {}
    # aiter: with the SWA pool it serves these models through unified_attention,
    # which loses a passkey 32K tokens back on Gemma 3 that triton retrieves;
    # drop it here once unified_attention retrieves it too.
    # wave, flex_attention: they never translate full-pool slots into SWA ones.
    backends = [
        backend
        for backend in attention_backends_of(view)
        if backend in ("aiter", "wave", "flex_attention")
    ]
    if not backends:
        return {}
    logger.warning(
        f"Disable hybrid SWA memory for {architectures[0]} on the {backends[0]} attention backend."
    )
    return {"disable_hybrid_swa_memory": True}


def _intel_xpu_pages_by_default(view: Any) -> bool:
    if not get_platform().is_xpu or view.page_size is not None:
        return False
    attention_backend = view.attention_backend
    if (
        attention_backend == "intel_xpu"
        and not xpu_has_xmx_support()
        and view.device == "xpu"
    ):
        attention_backend = "triton"
    return "intel_xpu" in (
        view.prefill_attention_backend or attention_backend,
        view.decode_attention_backend or attention_backend,
    )


def _intel_xpu_mamba_no_buffer(view: Any) -> bool:
    # State-free decode caches only KV, so no_buffer's page limit does not apply.
    if view.page_size is not None or decode_state_free_radix_of(view):
        return False
    # Mamba resolves after this snap, so predict its pick from the unsnapped view.
    resolved = _mamba_radix_cache_resolution(view)
    uses = view.uses_mamba_radix_cache or resolved.get("uses_mamba_radix_cache", False)
    strategy = resolved.get(
        "mamba_radix_cache_strategy", view.mamba_radix_cache_strategy
    )
    return uses and strategy == "no_buffer"


@register_post_process
def _intel_xpu_page_constraint(view: Any) -> dict:
    prefill_backend, decode_backend = attention_backends_of(view)
    if "intel_xpu" in (prefill_backend, decode_backend):
        mamba_no_buffer = _intel_xpu_mamba_no_buffer(view)
        if use_mla_backend(view):
            # sgl_kernel's mla_decode accepts only these; it has no page_size 1 path.
            supported_page_sizes = [16, 32, 64, 128]
            msg = "Intel XPU attention backend for MLA"
        else:
            # MHA page_size 1 goes through sgl_kernel's workaround (KV gather +
            # non-paged varlen attention); the paged kernel accepts only 64/128.
            supported_page_sizes = [1, 64, 128]
            msg = "Intel XPU attention backend"
        if mamba_no_buffer:
            if 1 not in supported_page_sizes:
                raise ValueError(
                    f"{msg} has no page_size 1 path, which the no_buffer Mamba radix "
                    "cache needs. Pass --disable-radix-cache or "
                    "--mamba-radix-cache-strategy extra_buffer."
                )
            logger.warning(
                f"{msg}: the no_buffer Mamba radix cache needs page_size 1, "
                "setting page_size to 1."
            )
            return {"page_size": 1}
        if view.page_size not in supported_page_sizes:
            logger.warning(
                f"{msg} only supports page_sizes of {supported_page_sizes}, changing page_size from {view.page_size} to 128."
            )
            return {"page_size": 128}
    return {}


@register_post_process
def _deterministic_aiter_prefill_page_size(view: Any) -> dict:
    # AITER batch prefill gives a row the same bits however its prompt is split only
    # when the split falls on a multiple of its 128-row query tile. Page size 128 puts
    # radix-cache prefixes and chunk ends there.
    if not (
        view.enable_deterministic_inference
        and getattr(view, "prefill_attention_backend", None) == "aiter"
    ):
        return {}
    chunk = view.chunked_prefill_size
    if chunk is not None and chunk > 0 and chunk % 128 != 0:
        raise ValueError(
            "Deterministic inference with aiter prefill attention needs a "
            f"--chunked-prefill-size that is a multiple of 128, got {chunk}."
        )
    if view.page_size is None or view.page_size % 128 != 0:
        logger.warning(
            "Deterministic inference with aiter prefill attention needs a page_size "
            f"that is a multiple of 128, changing page_size from {view.page_size} to 128."
        )
        return {"page_size": 128}
    return {}


@register_post_process
def _page_size_default(view: Any) -> dict:
    if view.page_size is not None:
        return {}

    # SHUFFLE 5D vectorized KV layout (aiter backend + pa_decode_gluon)
    # is tuned for and prefers page_size=64 — making it the default
    # when the layout flag is set avoids users having to pass
    # --page-size 64 explicitly. The env var is only consumed by the
    # ROCm AITER backend, so the auto-bump is gated on HIP; on other
    # platforms the SHUFFLE 5D pool has no consumer kernels and the
    # env var is silently ignored (see MHATokenToKVPool).
    if (
        get_platform().is_hip
        and envs.SGLANG_AITER_KV_CACHE_LAYOUT.get().lower() == "vectorized_5d"
    ):
        logger.info(
            "Setting page_size=64 as default for "
            "SGLANG_AITER_KV_CACHE_LAYOUT=vectorized_5d."
        )
        return {"page_size": 64}
    if not get_platform().is_musa:
        return {"page_size": 1}
    return {"page_size": 64}


@register_post_process
def _data_parallelism_defaults(view: Any) -> dict:
    if num_dp_ranks_of(view) == 1 and not ep_offset_joiner_of(view):
        return {"enable_dp_lm_head": False}
    return {}


@register_post_process
def _dcp_comm_backend_default(view: Any) -> dict:
    if view.dcp_comm_backend is not None:
        return {}
    if view.dcp_size <= 1:
        return {"dcp_comm_backend": "ag_rs"}
    platform = get_platform()
    if is_fi_a2a_supported(
        dcp_size=view.dcp_size,
        tp_size=view.tp_size,
        pp_size=view.pp_size,
        nnodes=view.nnodes,
    ):
        backend = "fi_a2a"
    elif platform.is_cuda or platform.is_hip or platform.is_xpu or platform.is_npu:
        backend = "a2a"
    else:
        backend = "ag_rs"
    logger.info(
        "DCP (dcp_size=%d) selects communication backend %r.",
        view.dcp_size,
        backend,
    )
    return {"dcp_comm_backend": backend}


@register_post_process
def _tp_lm_head_all_to_all_default(view: Any) -> dict:
    """Enable the TP LM-head all-to-all path only for pure-DP decode nodes.

    Prefill-only and colocated nodes keep the feature disabled by default: the
    LM-head weight layout is fixed at load time, so enabling the TP path would
    also move their long prefills away from the communication-free DP LM head.
    An explicit CLI value always wins.
    """
    if view.enable_tp_lm_head_all_to_all is not None:
        return {}

    enable = (
        view.disaggregation_mode == "decode"
        and view.attn_dp_size > 1
        and view.tp_size == view.attn_dp_size
        and view.attn_cp_size == 1
        and not view.enable_dp_lm_head
    )
    return {"enable_tp_lm_head_all_to_all": enable}


@register_post_process
def _dp_lm_head_validation(view: Any) -> dict:
    """Require DP attention for DP LM head and TP LM-head all-to-all."""
    if view.enable_dp_lm_head:
        assert attn_dp_enabled_of(view), (
            "--enable-dp-lm-head requires attention DP (--attn-dp-size)."
        )
    if view.enable_tp_lm_head_all_to_all:
        assert attn_dp_enabled_of(view), (
            "--enable-tp-lm-head-all-to-all requires attention DP (--attn-dp-size)."
        )
        assert not view.enable_dp_lm_head, (
            "--enable-tp-lm-head-all-to-all uses a TP-sharded LM head and is "
            "incompatible with --enable-dp-lm-head."
        )
        assert view.tp_size == view.attn_dp_size, (
            "--enable-tp-lm-head-all-to-all currently requires tp_size == "
            f"attn_dp_size, got tp_size={view.tp_size}, "
            f"attn_dp_size={view.attn_dp_size}."
        )
        assert view.attn_cp_size == 1, (
            "--enable-tp-lm-head-all-to-all currently requires "
            f"attn_cp_size == 1, got {view.attn_cp_size}."
        )
    return {}


@register_post_process
def _moe_runner_backend_quant_constraints(view: Any) -> dict:
    """Resolve MoE runner backends from quantization."""
    moe_runner_backend = view.moe_runner_backend
    if view.quantization == "nvfp4_online":
        use_megamoe_w4a16 = (
            view.moe_a2a_backend == "flashinfer_megamoe"
            and envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get()
        )
        if not get_platform().is_sm100:
            raise ValueError(
                "--quantization nvfp4_online is supported only on "
                "NVIDIA Blackwell SM100/SM103 GPUs."
            )
        if moe_runner_backend == "auto":
            moe_runner_backend = (
                "flashinfer_megamoe" if use_megamoe_w4a16 else "flashinfer_trtllm"
            )
        elif moe_runner_backend not in [
            "flashinfer_trtllm",
            "flashinfer_trtllm_routed",
            "flashinfer_cutedsl",
        ] and not (moe_runner_backend == "flashinfer_megamoe" and use_megamoe_w4a16):
            raise ValueError(
                "--quantization nvfp4_online supports only "
                "--moe-runner-backend flashinfer_trtllm or "
                "flashinfer_trtllm_routed, or flashinfer_cutedsl; "
                "flashinfer_megamoe requires --moe-a2a-backend flashinfer_megamoe "
                "and SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16=1."
            )
    # Ascend and Intel XPU run MXFP8 MoE on their own native paths; every backend
    # selected below is CUDA/ROCm-only. Forcing one here would not merely pick the
    # wrong runner: FusedMoE keys its w1/w3 shard swap ("flashinfer assumes w31")
    # and its 128-alignment round-up off flashinfer_trtllm, so the experts would
    # silently load with gate and up exchanged.
    if view.quantization == "mxfp8" and not (
        get_platform().is_npu or get_platform().is_xpu
    ):
        from sglang.srt.arg_groups.choices import MXFP8_MOE_RUNNER_BACKEND_CHOICES

        is_gfx95_mxfp8 = get_platform().is_hip and is_gfx95_supported()
        allowed = list(MXFP8_MOE_RUNNER_BACKEND_CHOICES)
        # A lora_* runner serves the MXFP8 experts through its own providers.
        if moe_runner_backend.startswith("lora_"):
            allowed.append(moe_runner_backend)
        # Every other entry is CUDA-only. Honor an explicit triton request on ROCm
        # instead of sending it back to flashinfer_trtllm, whose MoE apply path
        # imports flashinfer.
        if is_gfx95_mxfp8 or (get_platform().is_hip and moe_runner_backend == "triton"):
            allowed.append("triton")
        if is_gfx95_mxfp8:
            # the aiter MXFP8 MoE quant info is built only when aiter is enabled
            if use_aiter():
                allowed.append("aiter")

        if view.moe_a2a_backend == "flashinfer_megamoe":
            mxfp8_default = "flashinfer_megamoe"
        else:
            mxfp8_default = "triton" if is_gfx95_mxfp8 else "flashinfer_trtllm"

        if moe_runner_backend == "auto":
            moe_runner_backend = mxfp8_default
        elif moe_runner_backend not in allowed:
            logger.warning(
                "mxfp8 quantization supports only %s backends. Overriding %r.",
                ", ".join(allowed),
                moe_runner_backend,
            )
            moe_runner_backend = mxfp8_default
    if (
        moe_runner_backend == "auto"
        and view.quantization == "modelopt_fp4"
        and (get_platform().is_sm120 or get_platform().is_sm110)
    ):
        moe_runner_backend = "flashinfer_cutlass"
        logger.info(
            "Use flashinfer_cutlass as MoE runner backend on SM110/SM120 for "
            "modelopt_fp4 (trtllm-gen MoE kernels are SM100-only)"
        )
    if moe_runner_backend != view.moe_runner_backend:
        return {"moe_runner_backend": moe_runner_backend}
    return {}


@register_post_process
def _moe_runner_fusion_disable(view: Any) -> dict:
    """Disable shared-expert fusion for incompatible MoE runners."""
    runner = view.moe_runner_backend
    if runner in ("lora_triton", "lora_cutedsl", "lora_marlin"):
        logger.warning("LoRA MoE keeps shared experts separate for adapter attachment.")
        return {"disable_shared_experts_fusion": True}
    if runner == "flashinfer_cutedsl":
        logger.warning(
            "FlashInfer CuteDSL MoE is enabled. --disable-shared-experts-fusion is automatically set."
        )
        return {"disable_shared_experts_fusion": True}
    if runner in ("flashinfer_trtllm", "experimental_sgl_trtllm"):
        logger.warning(
            "FlashInfer TRTLLM MoE is enabled. --disable-shared-experts-fusion is automatically set."
        )
        return {"disable_shared_experts_fusion": True}
    if runner == "flashinfer_trtllm_routed":
        logger.warning(
            "FlashInfer TRTLLM routed MoE is enabled. --disable-shared-experts-fusion is automatically set."
        )
        return {"disable_shared_experts_fusion": True}
    if runner == "flashinfer_batch_invariant":
        logger.warning(
            "FlashInfer batch-invariant MoE is enabled. --disable-shared-experts-fusion is automatically set."
        )
        return {"disable_shared_experts_fusion": True}
    if view.device == "mlu":
        return {"disable_shared_experts_fusion": True}
    return {}


@register_post_process
def _a2a_fusion_adjustments(view: Any) -> dict:
    """Set shared-expert fusion requirements for the selected A2A backend."""
    if view.moe_a2a_backend in ("deepep", "megamoe") and view.enable_waterfill:
        if view.disable_shared_experts_fusion:
            logger.warning(
                "disable_shared_experts_fusion is overridden to False because Waterfill requires shared expert fusion."
            )
            return {"disable_shared_experts_fusion": False}
        return {}
    if view.moe_a2a_backend in ("flashinfer_nvlink_one_sided", "flashinfer_megamoe"):
        logger.warning(
            "Flashinfer MoE A2A is enabled. --disable-shared-experts-fusion is automatically set."
        )
        return {"disable_shared_experts_fusion": True}
    if view.moe_a2a_backend == "deepep_v2":
        # Fused shared experts are not validated with DeepEP v2.
        return {"disable_shared_experts_fusion": True}
    if view.moe_a2a_backend == "mscclpp":
        # The combine output is complete, so shared experts stay unfused and
        # replicated; every rank adds the full shared output after combine.
        return {"disable_shared_experts_fusion": True}
    return {}


# Every A2A backend that forces expert parallelism to span the TP group.
_A2A_EP_SPANNING_BACKENDS = frozenset(
    {
        "megamoe",
        "deepep",
        "deepep_v2",
        "mooncake",
        "nixl",
        "ascend_fuseep",
        "flashinfer_nvlink_one_sided",
        "flashinfer_megamoe",
        "mori",
        "mscclpp",
        "pplx",
        "ascend_ops",
        "deepep_v2",
        "mlu",
    }
)


@register_post_process
def _a2a_backend_overrides(view: Any) -> dict:

    moe_a2a_backend = view.moe_a2a_backend
    if view.enable_waterfill and moe_a2a_backend not in ("deepep", "megamoe"):
        logger.warning(
            "moe_a2a_backend is overridden to 'deepep' because Waterfill "
            "requires the DeepEP or MegaMOE backend."
        )
        moe_a2a_backend = "deepep"
    if moe_a2a_backend != view.moe_a2a_backend:
        return {"moe_a2a_backend": moe_a2a_backend}
    if moe_a2a_backend == "mlu" and view.moe_runner_backend == "auto":
        return {"moe_runner_backend": "mlu"}
    return {}


@register_post_process
def _a2a_ep_size(view: Any) -> dict:
    if view.moe_a2a_backend in _A2A_EP_SPANNING_BACKENDS:
        if view.ep_size != view.tp_size:
            logger.info(
                f"{view.moe_a2a_backend} MoE is enabled. The expert parallel size "
                f"is adjusted from {view.ep_size} to the tensor parallel size "
                f"[{view.tp_size}]."
            )
        return {"ep_size": view.tp_size}
    return {}


# Arbitrary: long enough that only a request passed over for minutes ages, so
# the caps leave shortest-prefill-first's order alone under normal load.
DEFAULT_SHORTEST_PREFILL_AGE_CAP_S = 240.0


@register_post_process
def _shortest_prefill_age_cap_default(view: Any) -> dict:
    if view.shortest_prefill_age_cap_s is not None:
        return {}
    if (
        view.schedule_policy != "shortest-prefill-first"
        or view.shortest_prefill_aging_factor
        or view.pp_size > 1
        or view.dllm_algorithm is not None
    ):
        return {"shortest_prefill_age_cap_s": 0.0}
    cap = DEFAULT_SHORTEST_PREFILL_AGE_CAP_S
    if view.shortest_prefill_hard_age_cap_s is not None:
        cap = min(cap, view.shortest_prefill_hard_age_cap_s)
    return {"shortest_prefill_age_cap_s": cap}


@register_post_process
def _pipeline_parallel_overlap_disable(view: Any) -> dict:
    if view.pp_size > 1:
        logger.warning("Pipeline parallelism is incompatible with overlap schedule.")
        return {"disable_overlap_schedule": True}
    return {}


@register_post_process
def _speculative_moe_runner_default(view: Any) -> dict:
    """Default the speculative (draft) MoE runner backend to the resolved
    target-model backend. Invoked at the head of the speculative-decoding
    hook, after the MoE kernel chain has resolved.

    flashinfer_megamoe routes by global expert id inside the mega kernel and
    only supports the quantized MoE layers it prepared weights for. Draft
    (MTP/NextN) layers are typically unquantized and run through a regular
    runner, so inheriting it would mismatch the draft's runner and corrupt
    expert-id dispatch. Default the draft to flashinfer_trtllm instead; users
    with a quantized draft can set --speculative-moe-runner-backend explicitly.
    (DeepGEMM megamoe is selected via the a2a backend and falls back per-layer
    when its weights are not prepared, so it needs no override.)

    A target-only lora_* runner defaults the draft to auto: the draft carries
    no adapters, so it takes the regular runner chain.
    """
    if view.speculative_moe_runner_backend is None:
        default = view.moe_runner_backend
        if default == "flashinfer_megamoe":
            default = "flashinfer_trtllm"
        elif default.startswith("lora_"):
            default = "auto"
        return {"speculative_moe_runner_backend": default}
    return {}


@register_post_process
def _gguf_quantization(view: Any) -> dict:
    from sglang.srt.hf_transformers import check_gguf_file

    if (view.load_format == "auto" or view.load_format == "gguf") and check_gguf_file(
        view.model_path
    ):
        return {"quantization": "gguf"}
    return {}


@register_post_process
def _dllm_attention_backend(view: Any) -> dict:
    if view.dllm_algorithm is None:
        return {}
    from sglang.srt.dllm.algorithm import get_algorithm_cls

    algorithm_cls = get_algorithm_cls(view.dllm_algorithm)
    if view.attention_backend in algorithm_cls.supported_attention_backends and all(
        getattr(view, field, None)
        in (None, *algorithm_cls.supported_attention_backends)
        for field in ("prefill_attention_backend", "decode_attention_backend")
    ):
        return {}
    if backend := algorithm_cls.required_attention_backend:
        fields = (
            "attention_backend",
            "prefill_attention_backend",
            "decode_attention_backend",
        )
        overrides = {
            field: backend for field in fields if getattr(view, field, None) != backend
        }
        if overrides:
            logger.warning(
                "%s requires the %s attention backend", view.dllm_algorithm, backend
            )
        return overrides
    if get_platform().is_hip:
        if view.attention_backend not in ["triton", "aiter"]:
            logger.warning(
                "Attention backend is set to triton for diffusion LLM inference on AMD GPUs"
            )
            return {"attention_backend": "triton"}
    elif get_platform().is_npu:
        if view.attention_backend != "ascend":
            logger.warning(
                "Attention backend is overridden to 'ascend' when running on NPU for diffusion LLM inference."
            )
            return {"attention_backend": "ascend"}
    elif view.cuda_graph_config.decode.backend != Backend.DISABLED:
        if view.attention_backend != "flashinfer":
            logger.warning(
                "Attention backend is set to flashinfer because of enabling cuda graph in diffusion LLM inference"
            )
            return {"attention_backend": "flashinfer"}
    return {}


@register_post_process
def _dllm_overlap_disable(view: Any) -> dict:
    if view.dllm_algorithm is None:
        return {}
    if view.disable_overlap_schedule:
        return {}
    from sglang.srt.dllm.algorithm import get_algorithm_cls
    from sglang.srt.dllm.algorithm.base import DeviceStepAlgorithm

    algorithm = get_algorithm_cls(view.dllm_algorithm)
    supports_overlap = (
        callable(getattr(algorithm, "run_overlap", None))
        if algorithm.requires_separate_context_encoding
        else issubclass(algorithm, DeviceStepAlgorithm)
    )
    if (
        supports_overlap
        and view.dllm_fdfo
        and view.device == "cuda"
        and get_platform().is_cuda
        and view.speculative_algorithm is None
        and not attn_dp_enabled_of(view)
    ):
        return {}
    logger.warning(
        "Disabling overlap scheduling for the current dLLM configuration (%s)",
        view.dllm_algorithm,
    )
    return {"disable_overlap_schedule": True}


@register_post_process
def _dllm_page_size(view: Any) -> dict:
    if view.dllm_algorithm is None:
        return {}
    from sglang.srt.dllm.config import DllmConfig

    config = DllmConfig.from_server_args(view)
    if not view.disable_radix_cache and view.page_size % config.block_size != 0:
        logger.warning(
            f"Setting page size to {config.block_size} for diffusion LLM inference"
        )
        return {"page_size": config.block_size}
    if view.page_size > config.block_size:
        # The page size must not exceed the DLLM block size.
        logger.warning(
            "WARNING: "
            f"The page size {view.page_size} should not be larger than dllm block size {config.block_size}."
            f"Page size now falls back to {config.block_size}"
        )
        return {"page_size": config.block_size}
    return {}


def validate_declarations(
    server_args: Any,
    declarations: Sequence[Tuple[str, Dict[str, Any]]],
) -> None:
    """Reject unknown or non-resolvable fields before publication."""
    # Non-dataclass fixtures carry no Arg metadata (mirrors the
    # resolvable_fields escape); only real ServerArgs is validated.
    if not is_record(server_args):
        return
    whitelist = resolvable_fields(type(server_args))
    for source, decl in declarations:
        unknown = set(decl) - whitelist
        if unknown:
            raise ValueError(
                f"{source}: {sorted(unknown)} not model-overridable; "
                "declarations are limited to the fields the publish gate "
                "accepts."
            )


@register_post_process
def _hrm_text_attention_force(view: Any) -> dict:
    """Force Triton for HRM-Text bidirectional prefix attention after backend resolution."""
    if view.attention_backend not in (None, "triton"):
        logger.warning(
            f"Overriding --attention-backend "
            f"{view.attention_backend!r} -> 'triton': only the "
            "Triton backend supports HRM-Text's bidirectional prefix "
            "attention."
        )
    return {"attention_backend": "triton"}


def should_report_expert_balancedness(server_args: Any) -> bool:
    cfg = resolving_view(server_args)
    return cfg.expert_balancedness_report_mode != "off"


def max_prefill_buffer_tokens(server_args: Any) -> int:
    """Prefill-buffer ceiling: chunked_prefill_size, except PP dynamic
    chunking can grow chunks toward max_prefill_tokens and probe at 1.25x.

    Records with a registered ceiling provider (see
    ``register_prefill_buffer_ceiling``) answer through it."""
    cfg = resolving_view(server_args)
    chunked = (
        cfg.chunked_prefill_size
        if cfg.chunked_prefill_size and cfg.chunked_prefill_size > 0
        else 0
    )
    tokens = chunked
    if cfg.enable_dynamic_chunking and cfg.pp_size > 1 and chunked:
        tokens = max(tokens, cfg.max_prefill_tokens or 0, math.ceil(chunked * 1.25))
    record = server_args
    if isinstance(server_args, (ResolvedView, ResolvingConfig)):
        record = record_of(server_args)
    return prefill_buffer_ceiling_of(record, tokens)


def flashinfer_a2a_max_dispatch_tokens_per_rank(prefill_buffer_tokens: int) -> int:
    """Per-rank token capacity of the FlashInfer A2A workspace; the allocation
    and the startup budget check must both read it from here."""
    configured = envs.SGLANG_FLASHINFER_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get()
    if configured is not None:
        return configured
    # max_running_requests is unresolved at model construction; 4096 covers the
    # per-DP-worker cap resolve_max_num_reqs applies, and _dummy_run.
    return max(prefill_buffer_tokens, 4096)


def mamba_cache_chunk_size(server_args: Any) -> int:
    # A cached prefix must end on both a tree page and a state snapshot.
    # Multimodal wrappers can carry the chunk size only on the text model.
    # A pre-seeded `_mamba_cache_chunk_size` (fixtures supply one so a dummy
    # model never loads an HF config) is honored as-is; otherwise the memo
    # is only kept once the record is resolved, because `page_size` below
    # is resolution-written.
    from sglang.srt.arg_groups.model_override_base import model_config_of

    if not hasattr(server_args, "_mamba_cache_chunk_size"):
        from sglang.srt.configs.mamba_utils import SnapshotGrid

        chunk_size = SnapshotGrid.for_model(model_config_of(server_args)).chunk_size
        page_size = resolved_view(server_args).page_size
        assert max(chunk_size, page_size) % min(chunk_size, page_size) == 0, (
            f"For SSM models, either chunk_size or page_size must be divisible by the other, got {chunk_size=}, {page_size=}"
        )
        if not getattr(server_args, "_resolution_finished", False):
            return max(chunk_size, page_size)
        server_args._mamba_cache_chunk_size = max(chunk_size, page_size)
    return server_args._mamba_cache_chunk_size


def max_speculative_num_draft_tokens(server_args: Any) -> Optional[int]:
    """Return the maximum draft-token count speculative decoding may use.

    Memoized only once the record is resolved: an answer computed off a raw
    record describes inputs resolution is about to rewrite (auto speculative
    sizing fills `speculative_num_draft_tokens` in), and a cache filled that
    early would keep answering with it.
    """
    cfg = resolving_view(server_args)

    memo = server_args.__dict__.get("_max_speculative_num_draft_tokens")
    if memo is not None:
        return memo
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    result = SpeculativeAlgorithm.from_string(
        cfg.speculative_algorithm
    ).resolve_max_speculative_num_draft_tokens(server_args)
    if (
        result is not None
        and cfg.speculative_num_draft_tokens is not None
        and result < cfg.speculative_num_draft_tokens
    ):
        raise ValueError(
            "The speculative algorithm declared "
            f"max_speculative_num_draft_tokens={result}, below the configured "
            "speculative_num_draft_tokens="
            f"{cfg.speculative_num_draft_tokens}."
        )
    if getattr(server_args, "_resolution_finished", False):
        server_args._max_speculative_num_draft_tokens = result
    return result
