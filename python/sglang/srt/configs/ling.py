from functools import partial
from typing import Literal

from msgspec import Struct, convert


class LingSparseConfig(Struct, frozen=True):
    compress_ratio: int
    weighted_pooling: bool
    token_budget: int
    index_n_heads: int
    rotary_dim: int
    k_norm_type: str
    k_norm_eps: float
    rope_input_layout: str
    position_axes: int
    index_head_dim: int = 128

    @property
    def index_width(self):
        # Align the budget plus the largest unfinished block for FlashMLA.
        return ((self.token_budget + self.compress_ratio - 2) // 128 + 1) * 128


def prepare_ling_rope_scaling(rope_scaling):
    if rope_scaling is None:
        return None
    rope = rope_scaling.copy()
    kind = rope.setdefault("rope_type", rope.get("type", "default"))
    if rope.get("type", kind) != kind:
        raise ValueError("Conflicting Ling RoPE types")
    if "mrope_section" in rope:
        rope.setdefault("video_rope", kind == "video_rope")
        yarn = kind in ("yarn", "deepseek_yarn") and "factor" in rope
        rope["rope_type"] = "deepseek_yarn" if yarn else "default"
        if "type" in rope:
            rope["type"] = rope["rope_type"]
    return rope


def resolve_ling_indexer_k_norm_eps(c):
    eps = getattr(c, "index_k_norm_eps", None)
    eps = getattr(c, "rms_norm_eps", 1e-6) if eps is None else eps
    if not 0 < convert(eps, float) < float("inf"):
        raise ValueError("Ling indexer K norm epsilon must be finite and positive")
    return eps


def _text_config(c):
    return getattr(c, "llm_config", None) or getattr(c, "text_config", None) or c


def is_ling_config(config):
    c = _text_config(config)
    names = {"BailingMoeV3ForCausalLM", "BailingMoeForCausalLMNextN"}
    archs = getattr(c, "architectures", None) or ()
    return getattr(c, "model_type", None) == "bailing_hybrid" or bool(
        names.intersection(archs)
    )


def ling_sparse_config_of(model_config):
    if hasattr(model_config, "ling_sparse_config"):
        return model_config.ling_sparse_config
    return resolve_ling_sparse_config(model_config.hf_config)


def resolve_ling_sparse_config(config) -> LingSparseConfig | None:
    if not is_ling_config(config):
        return None
    c = _text_config(config)
    get = partial(getattr, c)
    ratio = convert(get("index_compress_ratio", 1), int)
    if ratio == 1:
        return None
    if ratio not in (2, 4, 8):
        raise ValueError("Ling CSA requires index_compress_ratio in (2, 4, 8)")
    budget = convert(get("index_topk", None), int)
    if budget % ratio or not 0 < budget <= 2048 * ratio:
        raise ValueError("Ling CSA requires 1 to 2048 complete TopK blocks")
    if get("index_head_dim", 128) != 128 or get("index_quant_group_size", 128) != 128:
        raise ValueError("Ling CSA requires 128-wide index heads and groups")
    heads = convert(get("index_n_heads", None), int)
    dim = convert(get("qk_rope_head_dim", 64), int)
    if heads < 1 or dim % 2 or not 0 < dim <= 128:
        raise ValueError("Invalid Ling CSA head count or rotary dimension")
    rope = get("rope_parameters", None) or get("rope_scaling", None) or {}
    kind = rope.get("rope_type", rope.get("type"))
    video = rope.get("video_rope") or kind == "video_rope"
    axes = 3 if "mrope_section" in rope or video or kind == "mrope" else 1
    if axes == 3:
        t, h, w = convert(rope.get("mrope_section"), tuple[int, int, int])
        if min(t, h, w) < 0 or (t + h + w) * 2 != dim or (video and h != w):
            raise ValueError("Invalid Ling CSA mrope_section")
    norm = get("indexer_k_norm_type", None) or get("index_k_norm_type", "rms")
    norm = convert(norm.lower().removesuffix("norm"), Literal["rms", "layer"]) + "norm"
    weighted = convert(get("index_weighted_pooling", False), bool)
    interleave = get("indexer_rope_interleave", get("rope_interleave", True))
    layout = "interleaved" if convert(interleave, bool) else "split_half"
    eps = resolve_ling_indexer_k_norm_eps(c)
    return LingSparseConfig(
        ratio, weighted, budget, heads, dim, norm, eps, layout, axes
    )
