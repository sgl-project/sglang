import math

import msgspec


class LingSparseConfig(msgspec.Struct, frozen=True):
    compress_ratio: int
    weighted_pooling: bool
    token_budget: int
    index_n_heads: int
    rotary_dim: int
    k_norm_type: str
    k_norm_eps: float
    rope_input_layout: str
    rope_interleave_source: str
    position_axes: int
    index_head_dim: int = 128
    rope_output_layout: str = "split_half"

    @property
    def index_width(self):
        # FlashMLA needs a 128-aligned width including the uncompressed tail.
        return ((self.token_budget + self.compress_ratio - 2) // 128 + 1) * 128

    def validate_page_size(self, page_size):
        if page_size != 64:
            raise ValueError("Ling CSA requires page_size=64")

    def validate_model_dtype(self, dtype):
        if str(dtype) != "torch.bfloat16":
            raise ValueError("Ling CSA requires BF16 model activations")


def prepare_ling_rope_scaling(rope_scaling):
    if rope_scaling is None:
        return None
    rope = rope_scaling.copy()
    kind = rope.setdefault("rope_type", rope.get("type", "default"))
    if rope.get("type", kind) != kind:
        raise ValueError("Conflicting Ling RoPE types")
    if "mrope_section" in rope:
        rope.setdefault("video_rope", kind == "video_rope")
        scaled = kind in ("yarn", "deepseek_yarn") and "factor" in rope
        rope["rope_type"] = "deepseek_yarn" if scaled else "default"
        if "type" in rope:
            rope["type"] = rope["rope_type"]
    return rope


def resolve_ling_indexer_k_norm_eps(config):
    eps = getattr(config, "index_k_norm_eps", None)
    if eps is None:
        eps = getattr(config, "rms_norm_eps", 1e-6)
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Ling indexer K norm epsilon must be finite and positive")
    return eps


def _text_config(c):
    return getattr(c, "llm_config", None) or getattr(c, "text_config", None) or c


def is_ling_config(config):
    config = _text_config(config)
    return getattr(config, "model_type", None) == "bailing_hybrid" or any(
        arch in ("BailingMoeV3ForCausalLM", "BailingMoeForCausalLMNextN")
        for arch in (getattr(config, "architectures", None) or ())
    )


def ling_sparse_config_of(model_config):
    if hasattr(model_config, "ling_sparse_config"):
        return model_config.ling_sparse_config
    return resolve_ling_sparse_config(getattr(model_config, "hf_config", None))


def resolve_ling_sparse_config(config) -> LingSparseConfig | None:
    c = _text_config(config)
    ratio = getattr(c, "index_compress_ratio", 1)
    if not is_ling_config(c) or (type(ratio) is int and ratio == 1):
        return None
    if type(ratio) is not int or ratio not in (2, 4, 8):
        raise ValueError("Ling CSA requires index_compress_ratio in (2, 4, 8)")
    budget = getattr(c, "index_topk", None)
    if type(budget) is not int or budget % ratio or not 0 < budget <= 2048 * ratio:
        raise ValueError("Ling CSA requires 1 to 2048 complete TopK blocks")
    heads, dim = getattr(c, "index_n_heads", 0), getattr(c, "qk_rope_head_dim", 64)
    if type(heads) is not int or heads < 1:
        raise ValueError("Invalid Ling CSA head count")
    if type(dim) is not int or dim % 2 or not 0 < dim <= 128:
        raise ValueError("Invalid Ling CSA rotary dimension")
    for name in ("index_head_dim", "index_quant_group_size"):
        if getattr(c, name, 128) != 128:
            raise ValueError(f"Ling CSA requires {name}=128")
    weighted = getattr(c, "index_weighted_pooling", False)
    source = "indexer_rope_interleave"
    if not hasattr(c, source):
        source = "rope_interleave"
    interleave = getattr(c, source, True)
    if not isinstance(weighted, bool) or not isinstance(interleave, bool):
        raise ValueError("Ling CSA pooling and rotary flags must be boolean")
    alias = getattr(c, "indexer_k_norm_type", None)
    norm = alias or getattr(c, "index_k_norm_type", "rms")
    norm = str(norm).lower().removesuffix("norm")
    if norm not in ("rms", "layer"):
        raise ValueError("Unsupported Ling CSA key normalization")
    rope = getattr(c, "rope_parameters", None) or getattr(c, "rope_scaling", None) or {}
    sections = rope.get("mrope_section")
    kind = rope.get("rope_type", rope.get("type"))
    video = rope.get("video_rope") or kind == "video_rope"
    if ("mrope_section" in rope or video or kind == "mrope") and (
        not isinstance(sections, (tuple, list))
        or len(sections) != 3
        or any(type(n) is not int or n < 0 for n in sections)
        or sum(sections) * 2 != dim
        or (video and sections[1] != sections[2])
    ):
        raise ValueError("Invalid Ling CSA mrope_section")
    eps = resolve_ling_indexer_k_norm_eps(c)
    layout = "interleaved" if interleave else "split_half"
    axes = 3 if sections else 1
    return LingSparseConfig(
        ratio, weighted, budget, heads, dim, norm + "norm", eps, layout, source, axes
    )
