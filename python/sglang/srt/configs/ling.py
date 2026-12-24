"""Model identification and sparse attention configuration for Ling models."""

import math
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum


def normalize_ling_rope_scaling(rope_scaling):
    """Preserve the checkpoint's RoPE type without mutating its dictionary."""
    if rope_scaling is None:
        return None
    result = deepcopy(rope_scaling)
    legacy, current = result.get("type"), result.get("rope_type")
    if legacy is not None and current is not None and legacy != current:
        raise ValueError(f"Conflicting Ling RoPE types: {legacy!r} and {current!r}")
    rope_type = current or legacy or "default"
    result["rope_type"] = rope_type
    if "type" in result:
        result["type"] = rope_type
    return result


def resolve_ling_mrope_kind(rope_scaling, *, require_explicit=False):
    """Resolve frequency-axis routing, independently of q/k pair layout."""
    rope = normalize_ling_rope_scaling(rope_scaling) or {}
    kind = rope.get("rope_type", "default")
    video = rope.get("video_rope")
    if "video_rope" in rope and not isinstance(video, bool):
        raise ValueError("Ling video_rope must be boolean")
    if kind in ("mrope", "video_rope"):
        if video is not None and video != (kind == "video_rope"):
            raise ValueError("Conflicting Ling rope_type and video_rope")
        return kind
    if kind in ("yarn", "deepseek_yarn") and video is True:
        return "video_rope"
    if kind != "default":
        raise ValueError(f"Ling mRoPE does not support rope_type={kind!r}")
    if video is None and require_explicit:
        raise ValueError(
            "Ling CSA mRoPE requires an explicit mrope/video_rope type or "
            "video_rope boolean; section alone does not specify frequency routing"
        )
    return "video_rope" if video else "mrope"


def validate_ling_mrope_scaling(rope_scaling, rotary_dim, *, require_explicit=False):
    """Validate multimodal rotary settings."""
    rope = normalize_ling_rope_scaling(rope_scaling) or {}
    kind = resolve_ling_mrope_kind(rope, require_explicit=require_explicit)
    sections = rope.get("mrope_section")
    if (
        not isinstance(sections, (list, tuple))
        or len(sections) != 3
        or any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in sections)
        or sum(sections) * 2 != rotary_dim
    ):
        raise ValueError(
            "Ling mrope_section must contain three nonnegative integers "
            "covering half the rotary dimension"
        )
    if kind == "video_rope" and sections[1] != sections[2]:
        raise ValueError("Ling video_rope requires equal H/W mrope_section values")
    for name in ("mrope_interleaved", "mrope_interleaved_glm"):
        if rope.get(name, False) is not False:
            raise ValueError(f"Ling mRoPE does not support {name}")
    # YaRN is supported for Bailing's H/W-interleaved VideoRoPE layout.
    # Other frequency layouts retain their existing unscaled contract.
    yarn = rope.get("rope_type") in ("yarn", "deepseek_yarn")
    if yarn:
        for name, default in (
            ("factor", 1),
            ("original_max_position_embeddings", 1),
            ("beta_fast", 32),
            ("beta_slow", 1),
        ):
            value = rope.get(name, default)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"Ling VideoRoPE YaRN requires positive finite {name}")
    neutral_scaling = {
        "factor": 1,
        "attention_factor": 1,
        "mscale": 1,
        "mscale_all_dim": 0,
        "seq_len_interpolation_factor": 1,
    }
    for name, neutral in neutral_scaling.items():
        if yarn and name in ("factor", "mscale", "mscale_all_dim"):
            continue
        value = rope.get(name, neutral)
        if isinstance(value, bool) or value != neutral:
            raise ValueError(f"Ling mRoPE does not support nontrivial {name}")
    for name in ("beta_fast", "beta_slow", "short_factor", "long_factor", "use_fope"):
        if yarn and name in ("beta_fast", "beta_slow"):
            continue
        if name in rope and rope[name] is not False:
            raise ValueError(f"Ling mRoPE does not support {name}")
    return kind


def prepare_ling_rope_scaling(rope_scaling):
    """Own the per-layer config and resolve axis routing separately from YaRN."""
    rope = normalize_ling_rope_scaling(rope_scaling)
    if rope and "mrope_section" in rope:
        video = resolve_ling_mrope_kind(rope) == "video_rope"
        # Only VideoRoPE uses the DeepSeek YaRN adapter. Preserve the requested
        # 1D implementation, including generic YaRN's fractional correction
        # boundaries (truncate=False), for language-only attention/indexers.
        scaled = rope["rope_type"] in ("yarn", "deepseek_yarn") and "factor" in rope
        rope["rope_type"] = "deepseek_yarn" if scaled else "default"
        if "type" in rope:
            rope["type"] = rope["rope_type"]
        rope["video_rope"] = video
    return rope


def resolve_ling_indexer_k_norm_eps(config):
    """Use the same Indexer-only epsilon override for token DSA and CSA."""
    eps = getattr(config, "index_k_norm_eps", None)
    if eps is None:
        eps = getattr(config, "rms_norm_eps", 1e-6)
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(eps)
        or eps <= 0
    ):
        raise ValueError(
            "Ling indexer K normalization epsilon must be a finite positive number, "
            f"got {eps!r}"
        )
    return eps


def _text_config(config):
    # Match get_hf_text_config's Ling wrapper normalization without importing
    # transformers (configuration validation must also work in CPU tooling).
    return (
        getattr(config, "llm_config", None)
        or getattr(config, "text_config", None)
        or config
    )


def is_ling_config(config) -> bool:
    config = _text_config(config)
    return getattr(config, "model_type", None) == "bailing_hybrid" or any(
        arch in ("BailingMoeV3ForCausalLM", "BailingMoeForCausalLMNextN")
        for arch in (getattr(config, "architectures", None) or ())
    )


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Ling CSA {name} must be a positive integer, got {value!r}")
    return value


def _norm_type(value):
    normalized = {
        "rms": "rmsnorm",
        "rmsnorm": "rmsnorm",
        "layer": "layernorm",
        "layernorm": "layernorm",
    }.get(str(value).lower())
    if normalized is None:
        raise ValueError(f"Unsupported Ling indexer K normalization: {value!r}")
    return normalized


class LingSparseMode(str, Enum):
    DSA = "dsa"
    CSA = "csa"


@dataclass(frozen=True)
class LingSparseConfig:
    compress_ratio: int
    weighted_pooling: bool
    index_topk: int
    index_head_dim: int
    index_n_heads: int
    rotary_dim: int
    k_norm_type: str
    k_norm_eps: float
    rope_interleave: bool
    rope_interleave_source: str
    rope_input_layout: str
    rope_output_layout: str
    position_axes: int
    rope_theta: float
    rope_type: str
    mrope_section: tuple
    weight_layout: str = "native"
    index_quant_group_size: int = 128

    @property
    def mode(self) -> LingSparseMode:
        return LingSparseMode.CSA if self.compress_ratio > 1 else LingSparseMode.DSA

    @property
    def is_csa(self) -> bool:
        return self.mode is LingSparseMode.CSA

    @property
    def token_budget(self):
        return self.index_topk

    @property
    def block_budget(self):
        return self.index_topk // self.compress_ratio

    @property
    def index_width(self):
        if not self.index_topk:
            return 0
        return ((self.index_topk + self.compress_ratio - 2) // 128 + 1) * 128

    @property
    def max_valid_tokens(self):
        return self.token_budget + self.compress_ratio - 1

    def validate_page_size(self, page_size: int):
        if self.is_csa and (page_size != 64 or page_size % self.compress_ratio):
            raise ValueError(
                "Ling CSA requires token page_size=64 divisible by "
                f"index_compress_ratio={self.compress_ratio}, got {page_size}"
            )

    def validate_model_dtype(self, dtype):
        # ModelConfig passes the resolved torch.dtype, after applying 'auto'.
        # String comparison keeps this configuration module device independent.
        if self.is_csa and str(dtype) != "torch.bfloat16":
            raise ValueError(f"Ling CSA requires BF16 model activations, got {dtype}")


def ling_sparse_config_of(model_config) -> LingSparseConfig | None:
    """Read the per-runner plan. Lightweight config views may expose only HF fields."""
    if hasattr(model_config, "ling_sparse_config"):
        return model_config.ling_sparse_config
    return resolve_ling_sparse_config(getattr(model_config, "hf_config", None))


def is_ling_csa_mxfp4(model_config) -> bool:
    """Only Ling CSA with packed MXFP4 experts needs the mixed-layout rules."""
    if not getattr(model_config, "is_fp4_experts", False):
        return False
    sparse = ling_sparse_config_of(model_config)
    return sparse is not None and sparse.is_csa


def resolve_ling_sparse_config(config) -> LingSparseConfig | None:
    """Resolve the supplied model's CSA settings, or return None for non-CSA models.

    Family identity is independent of sparse mode. Use the same architecture
    and index_topk predicate as attention's indexer construction path.
    """
    config = _text_config(config)
    if not is_ling_config(config) or not hasattr(config, "index_compress_ratio"):
        return None
    ratio = _positive_int(
        getattr(config, "index_compress_ratio", 1), "index_compress_ratio"
    )
    is_csa = ratio > 1
    weighted = getattr(config, "index_weighted_pooling", False)
    if not isinstance(weighted, bool):
        raise ValueError("Ling CSA index_weighted_pooling must be boolean")
    if weighted and not is_csa:
        raise ValueError("Ling weighted pooling requires index_compress_ratio > 1")
    if getattr(config, "index_topk", None) is None:
        if is_csa:
            raise ValueError("Ling compression requires an active sparse indexer")
        return None
    if not is_csa:
        return None
    if getattr(config, "full_attention_type", "mla") != "mla":
        raise ValueError("Ling CSA requires full_attention_type='mla'")
    topk = _positive_int(config.index_topk, "index_topk")
    if topk % ratio:
        raise ValueError(
            "Ling CSA index_topk must be divisible by index_compress_ratio"
        )
    norm = getattr(config, "index_k_norm_type", "rms")
    alias = getattr(config, "indexer_k_norm_type", None)
    explicit_norm = getattr(
        config, "_index_k_norm_type_explicit", hasattr(config, "index_k_norm_type")
    )
    if alias is not None and explicit_norm and _norm_type(norm) != _norm_type(alias):
        raise ValueError("Conflicting index_k_norm_type and indexer_k_norm_type")
    norm = _norm_type(alias if alias is not None else norm)
    explicit_rope = getattr(
        config,
        "_indexer_rope_interleave_explicit",
        hasattr(config, "indexer_rope_interleave"),
    )
    if explicit_rope:
        interleave = config.indexer_rope_interleave
        source = "indexer_rope_interleave"
    else:
        interleave = getattr(config, "rope_interleave", True)
        source = "rope_interleave"
    if not isinstance(interleave, bool):
        raise ValueError("Ling indexer_rope_interleave must be boolean")
    rope = (
        normalize_ling_rope_scaling(
            getattr(config, "rope_parameters", None)
            or getattr(config, "rope_scaling", None)
        )
        or {}
    )
    raw_sections = rope.get("mrope_section")
    sections = tuple(raw_sections) if isinstance(raw_sections, (list, tuple)) else ()
    rope_type = rope.get("rope_type", "default")
    rotary_dim = getattr(config, "qk_rope_head_dim", 64)
    head_dim = getattr(config, "index_head_dim", 128)
    n_heads = getattr(config, "index_n_heads", 0)
    if head_dim != 128:
        raise ValueError("Ling CSA requires index_head_dim=128")
    _positive_int(n_heads, "index_n_heads")
    if (
        isinstance(rotary_dim, bool)
        or not isinstance(rotary_dim, int)
        or not 0 < rotary_dim <= head_dim
        or rotary_dim % 2
    ):
        raise ValueError(
            "Ling CSA qk_rope_head_dim must be positive, even, and <= index_head_dim"
        )
    if (
        raw_sections is not None
        or rope.get("video_rope", False) is not False
        or rope_type in ("mrope", "video_rope")
    ):
        for marker, name in (("_ling_vl_mrope_section_explicit", "mrope_section"),):
            if getattr(config, marker, True) is not True:
                raise ValueError(f"Ling CSA VL requires explicit {name}")
        rope_type = validate_ling_mrope_scaling(rope, rotary_dim, require_explicit=True)
        if not explicit_norm and alias is None:
            raise ValueError(
                "Ling CSA VL requires explicit index_k_norm_type (or "
                "indexer_k_norm_type) and index_k_norm_eps"
            )
        if getattr(config, "index_k_norm_eps", None) is None:
            raise ValueError("Ling CSA VL requires explicit index_k_norm_eps")
        if getattr(config, "language_model_only", False):
            raise ValueError("Ling CSA VL does not support language_model_only")
    if getattr(config, "use_mla_nope", False):
        raise ValueError("Ling CSA does not support use_mla_nope")
    for name in (
        "index_init_tokens",
        "index_local_tokens",
        "index_skip_topk_offset",
    ):
        if getattr(config, name, 0):
            raise ValueError(f"Ling CSA does not support {name}")
    if (
        getattr(config, "index_topk_freq", 1) != 1
        or getattr(config, "index_topk_pattern", None) is not None
    ):
        raise ValueError(
            "Ling CSA recomputes top-k at every MLA layer; cross-layer top-k reuse is unsupported"
        )
    eps = resolve_ling_indexer_k_norm_eps(config)
    # This group size applies to indexer Q/K activations. Legacy checkpoints use G128.
    field = "index_quant_group_size"
    legacy = "ling_csa_index_quant_group_size"
    if hasattr(config, legacy):
        alias_group = _positive_int(getattr(config, legacy), legacy)
        group = _positive_int(getattr(config, field, alias_group), field)
        if group != alias_group:
            raise ValueError(f"Conflicting {field}={group} and {legacy}={alias_group}")
    else:
        group = _positive_int(getattr(config, field, 128), field)
    if group not in (32, 128):
        raise ValueError("index_quant_group_size must be 128, or 32 for Ling CSA")
    result = LingSparseConfig(
        index_quant_group_size=group,
        compress_ratio=ratio,
        weighted_pooling=weighted,
        index_topk=topk,
        index_head_dim=head_dim,
        index_n_heads=n_heads,
        rotary_dim=rotary_dim,
        k_norm_type=norm,
        k_norm_eps=eps,
        rope_interleave=interleave,
        rope_interleave_source=source,
        rope_input_layout="interleaved" if interleave else "split_half",
        # Both Ling adapters produce split-half channels before Hadamard/FP8.
        rope_output_layout="split_half",
        position_axes=3 if sections else 1,
        rope_theta=rope.get("rope_theta", getattr(config, "rope_theta", 10000.0)),
        rope_type=rope_type,
        mrope_section=sections,
    )
    return result


def normalize_csa_vl_rope(text_config, wrapper, sections):
    """Reconcile the nested and legacy VL RoPE fields before layer creation."""
    if wrapper.get("language_model_only", False):
        raise ValueError("Ling CSA VL does not support language_model_only")
    if sections is None:
        raise ValueError("Ling CSA VL requires explicit mrope_section")
    rope = normalize_ling_rope_scaling(text_config.rope_parameters) or {}
    kinds = set()
    if "video_rope" in rope or rope.get("rope_type") in ("mrope", "video_rope"):
        kinds.add(resolve_ling_mrope_kind(rope))
    for source in (wrapper, vars(text_config)):
        for field in ("rope_type", "position_embedding_type"):
            kind = source.get(field)
            if kind is not None:
                if kind not in ("mrope", "video_rope"):
                    raise ValueError(f"Unsupported Ling VL {field}={kind!r}")
                kinds.add(kind)
    if len(kinds) > 1:
        raise ValueError("Conflicting Ling VL mrope/video_rope types")
    kind = next(iter(kinds), "video_rope")
    rope.update(mrope_section=sections, video_rope=kind == "video_rope")
    validate_ling_mrope_scaling(
        rope, text_config.qk_rope_head_dim, require_explicit=True
    )
    return prepare_ling_rope_scaling(rope)
