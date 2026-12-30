"""Translate NexN3 checkpoint configs to the DeepSeek-V4 runtime's flat schema."""

import math
from typing import Any

from transformers import DeepseekV3Config

from sglang.srt.configs.draft_model_config import register_draft_model_config

_NEX_N3_ARCHITECTURE = "NexN3ForCausalLM"
# The architectures values that also select NexN3: null, empty, or the
# DeepSeek-V4 class name legacy checkpoints may carry.
_LEGACY_ARCHITECTURES = (None, [], ["DeepseekV4ForCausalLM"])
# Switches the V4 runtime never reads; it always runs the listed value.
_SUPPORTED_SWITCHES = {
    "csa_stage_mode": "sparse",
    "dsa_indexer_enabled": True,
    "dsa_indexer_use_for_attention": True,
    "enable_attnres": False,
    "enable_hyper_connection": True,
}
_ROPE_TYPE_ALIASES = ("type", "rope_type")
# The V4 flat rope_scaling keys; the runtime reads nothing else of the compress branch.
_FLAT_ROPE_KEYS = (
    *_ROPE_TYPE_ALIASES,
    "factor",
    "original_max_position_embeddings",
    "beta_fast",
    "beta_slow",
)
# layer_types and compress_rates restate compress_ratios, the schedule the V4
# runtime reads; auto_map names the checkpoint's remote classes this config replaces.
_DROPPED_KEYS = ("layer_types", "compress_rates", "auto_map")
# The dmodel_router_dtype values the V4 runtime implements, as its router_fp32 flag.
_ROUTER_FP32 = {"float32": True, "bfloat16": False}
# The V4 runtime reads n_dense_layers; generic code reads first_k_dense_replace.
_DENSE_LAYER_KEYS = ("n_dense_layers", "first_k_dense_replace")
_EXPERT_GROUP_KEYS = {"n_group", "topk_group"}
# Uncompressed layers run unscaled RoPE at main's rope_theta, the only main key
# the runtime reads; partial_rotary_factor is checked against the head dims.
_UNSCALED_MAIN_ROPE = {"type": "default", "rope_type": "default", "factor": 1}
# The V4 attention backend and KV layout are built for 512-wide heads that rotate
# their last 64 channels.
_RUNTIME_HEAD_DIM = 512
_RUNTIME_ROPE_DIM = 64
# The compress keys transformers derives the YaRN attention factor from.
_COMPRESS_SCALE_KEYS = ("attention_factor", "mscale", "mscale_all_dim")
# The nested keys the flat schema drops but the runtime still constrains.
_BRANCH_ROPE_KEYS = {
    "main": ("partial_rotary_factor",),
    "compress": ("partial_rotary_factor", *_COMPRESS_SCALE_KEYS),
}
# "identity" keeps only the pre/post gates; "sinkhorn" mixes the streams.
_RESIDUAL_MODES = ("sinkhorn", "identity")


def _check_supported_switches(values: dict) -> None:
    for key, supported in _SUPPORTED_SWITCHES.items():
        if key in values and values[key] != supported:
            raise ValueError(
                f"Unsupported nex_n3 config: {key}={values[key]!r}; "
                f"the DeepSeek-V4 runtime only implements {supported!r}"
            )


def _check_residual_mode(values: dict) -> None:
    if "hc_residual_mode" not in values:
        return
    mode = values["hc_residual_mode"]
    if mode not in _RESIDUAL_MODES:
        raise ValueError(
            f"Unsupported nex_n3 config: hc_residual_mode={mode!r}; "
            f"the DeepSeek-V4 runtime only implements {_RESIDUAL_MODES!r}"
        )


def _check_ungrouped_routing(*, n_group, topk_group) -> None:
    # The V4 runtime never limits routing to topk_group of n_group expert groups.
    if n_group is not None and topk_group is not None and topk_group < n_group:
        raise ValueError(
            f"Unsupported nex_n3 config: topk_group={topk_group!r} with "
            f"n_group={n_group!r}; the DeepSeek-V4 runtime only implements "
            "ungrouped routing (topk_group >= n_group)"
        )


def _nested_rope(values: dict) -> dict:
    # The checkpoint's per-branch RoPE; empty once flattened to the V4 schema.
    rope = values.get("rope_scaling") or values.get("rope_parameters")
    if not isinstance(rope, dict) or not {"main", "compress"} & rope.keys():
        return {}
    return rope


def _branch_rope(values: dict) -> dict:
    # A flat dict is the V4 schema's compress branch.
    rope = values.get("rope_scaling") or values.get("rope_parameters")
    if not isinstance(rope, dict):
        return {}
    return _nested_rope(values) or {"compress": rope}


def _given_branch_rope(rope: dict) -> dict:
    # Per branch the rope dict declares, the _BRANCH_ROPE_KEYS it gives.
    given = {}
    for branch, keys in _BRANCH_ROPE_KEYS.items():
        if branch in rope:
            settings = rope[branch] or {}
            given[branch] = {key: settings[key] for key in keys if key in settings}
    return given


def _checkpoint_branch_rope(rope: dict) -> dict:
    settings = _given_branch_rope(rope)
    if "compress" in settings:
        # transformers reads an absent scale key as None; holding all three marks
        # a compress branch whose attention factor transformers derives.
        settings["compress"] = {
            **dict.fromkeys(_COMPRESS_SCALE_KEYS),
            **settings["compress"],
        }
    return settings


def _merge_branch_rope(*, loaded: dict, override: dict) -> dict:
    return {
        branch: {**loaded.get(branch, {}), **override.get(branch, {})}
        for branch in _BRANCH_ROPE_KEYS
        if branch in loaded or branch in override
    }


def _check_rotary_factors(*, settings: dict, rope_dim: int, head_dim: int) -> None:
    # The runtime rotates qk_rope_head_dim channels of each head_dim head.
    supported = rope_dim / head_dim
    for branch, given in settings.items():
        if "partial_rotary_factor" not in given:
            continue
        factor = given["partial_rotary_factor"]
        if factor != supported:
            raise ValueError(
                "Unsupported nex_n3 config: "
                f"rope_scaling.{branch}.partial_rotary_factor={factor!r}; "
                f"the DeepSeek-V4 runtime only implements {supported!r}"
            )


def _yarn_mscale(*, factor: float, mscale: float) -> float:
    return 1.0 if factor <= 1 else 0.1 * mscale * math.log(factor) + 1.0


def _yarn_attention_factor(*, compress: dict, factor: float) -> float:
    # transformers 5.19.0 _compute_yarn_parameters: an explicit attention_factor,
    # else a truthy mscale pair, else factor alone.
    if compress.get("attention_factor") is not None:
        return compress["attention_factor"]
    mscale, mscale_all_dim = compress.get("mscale"), compress.get("mscale_all_dim")
    if mscale and mscale_all_dim:
        return _yarn_mscale(factor=factor, mscale=mscale) / _yarn_mscale(
            factor=factor, mscale=mscale_all_dim
        )
    return _yarn_mscale(factor=factor, mscale=1)


def _check_compress_attention_factor(*, settings: dict, factor: float) -> None:
    compress = settings.get("compress", {})
    # Without a scale key the branch is the flat V4 schema, unit by definition.
    if not any(key in compress for key in _COMPRESS_SCALE_KEYS):
        return
    attention_factor = _yarn_attention_factor(compress=compress, factor=factor)
    # The runtime's compressed YaRN tables have unit magnitude.
    if attention_factor != 1.0:
        given = ", ".join(
            f"{key}={compress.get(key)!r}" for key in _COMPRESS_SCALE_KEYS
        )
        raise ValueError(
            f"Unsupported nex_n3 config: rope_scaling.compress.{given} with "
            f"factor={factor!r} give an attention factor of {attention_factor!r}; "
            "the DeepSeek-V4 runtime only implements 1.0 (declare "
            "attention_factor: 1.0 if the model was trained at unit scale)"
        )


def _effective_rope_factor(*, overrides: dict, loaded: dict) -> float:
    # get_config merges a rope dict override into the loaded one; 1.0 is the
    # runtime's default factor.
    rope = overrides.get("rope_scaling") or overrides.get("rope_parameters")
    if isinstance(rope, dict):
        loaded = {**loaded, **rope}
    return loaded.get("factor", 1.0)


def _check_main_rope(main: dict) -> None:
    for key, value in main.items():
        # partial_rotary_factor is checked once the head dims are resolved.
        if key in ("rope_theta", "partial_rotary_factor"):
            continue
        if key in _UNSCALED_MAIN_ROPE:
            supported = _UNSCALED_MAIN_ROPE[key]
        else:
            raise ValueError(
                f"Unsupported nex_n3 config: rope_scaling.main.{key}={value!r}; "
                "the DeepSeek-V4 runtime runs uncompressed layers on unscaled RoPE"
            )
        if value != supported:
            raise ValueError(
                f"Unsupported nex_n3 config: rope_scaling.main.{key}={value!r}; "
                f"the DeepSeek-V4 runtime only implements {supported!r}"
            )


def _resolve_router_dtype(values: dict) -> None:
    if "dmodel_router_dtype" not in values:
        return
    router_dtype = values.pop("dmodel_router_dtype")
    if router_dtype not in _ROUTER_FP32:
        raise ValueError(
            f"Unsupported nex_n3 config: dmodel_router_dtype={router_dtype!r}; "
            f"the DeepSeek-V4 runtime only implements {tuple(_ROUTER_FP32)!r}"
        )
    values["router_fp32"] = _ROUTER_FP32[router_dtype]


def _sync_dense_layers(values: dict) -> None:
    # A null key counts as absent, so the other key gives the count.
    given = {key: values.pop(key, None) for key in _DENSE_LAYER_KEYS}
    counts = {count for count in given.values() if count is not None}
    if len(counts) > 1:
        raise ValueError(
            f"Unsupported nex_n3 config: n_dense_layers={given['n_dense_layers']!r} "
            f"and first_k_dense_replace={given['first_k_dense_replace']!r}; "
            "the DeepSeek-V4 runtime only implements one dense-layer count"
        )
    if counts:
        values["n_dense_layers"] = values["first_k_dense_replace"] = counts.pop()


def _flatten_rope(values: dict) -> None:
    rope = _nested_rope(values)
    if not rope:
        return
    main = rope.get("main") or {}
    _check_main_rope(main)
    compress = rope.get("compress") or {}
    flat = {key: compress[key] for key in _FLAT_ROPE_KEYS if key in compress}
    if "rope_theta" in main:
        # Also inside the dict: an override merges into rope_parameters,
        # whose rope_theta get_rope_config reads before the attribute.
        values["rope_theta"] = flat["rope_theta"] = main["rope_theta"]
    if "rope_theta" in compress:
        values["compress_rope_theta"] = compress["rope_theta"]
    values.pop("rope_parameters", None)
    values["rope_scaling"] = flat


def _sync_rope_type_aliases(values: dict) -> None:
    # A loaded config holds both aliases, so after get_config's merge
    # the one an override leaves out would still name the checkpoint's type.
    for key in ("rope_scaling", "rope_parameters"):
        rope = values.get(key)
        if not isinstance(rope, dict):
            continue
        given = [rope[alias] for alias in _ROPE_TYPE_ALIASES if alias in rope]
        if len(given) == 1:
            values[key] = {**rope, **dict.fromkeys(_ROPE_TYPE_ALIASES, given[0])}


def _sync_main_rope_theta(values: dict) -> None:
    # get_rope_config reads the rope dict's rope_theta before the attribute,
    # so a top-level override must reach the dict; one given there wins.
    if "rope_theta" not in values:
        return
    key = "rope_scaling" if "rope_scaling" in values else "rope_parameters"
    rope = values.get(key, {})
    if isinstance(rope, dict):
        values[key] = {"rope_theta": values["rope_theta"], **rope}


def _resolve_architectures(values: dict) -> None:
    # Some NexN3 checkpoints name the DeepSeek-V4 class, or no class at all.
    if "architectures" in values and values["architectures"] in _LEGACY_ARCHITECTURES:
        values["architectures"] = [_NEX_N3_ARCHITECTURE]


def normalize_nex_n3_config(values: dict) -> dict:
    values = dict(values)
    _check_supported_switches(values)
    _check_residual_mode(values)
    _resolve_architectures(values)
    _flatten_rope(values)
    _resolve_router_dtype(values)
    _sync_dense_layers(values)
    for key in ("num_nextn_predict_layers", "num_hash_layers"):
        if key in values and values[key] is None:
            values[key] = 0
    for key in _DROPPED_KEYS:
        values.pop(key, None)
    return values


class NexN3Config(DeepseekV3Config):
    model_type = "nex_n3"
    # The DeepSeek-V4 runtime defaults, as hf_transformers' _DeepseekV4ConfigAlias
    # declares them; NexN3 checkpoints omit these keys.
    hc_pre_from_prev_sublayer = False
    # V4 normalizes each attention query head (weightless rmsnorm) before RoPE.
    q_head_norm = True
    kv_source_layer_ids = ()
    index_source_layer_ids = ()
    candidate_source_layer_id = -1
    candidate_topk_blocks = 0
    candidate_block_size = 0
    engram_layer_ids = ()
    engram_num_embeddings = ()
    engram_max_ngram_size = 1
    engram_vocab_size = 0
    engram_n_heads = 0
    engram_head_dim = 0
    engram_pad_token_id = 2
    engram_compressed_vocab_size = 0
    hc_residual_mode = "identity"
    # The first n_dense_layers decoder layers run a dense FFN instead of a MoE.
    n_dense_layers = 0
    swiglu_limit = None
    router_fp32 = False
    # The _BRANCH_ROPE_KEYS each declared branch gives, kept because the
    # flat schema drops them; overrides are judged on them merged with their own.
    branch_rope_settings = {}

    def __init__(self, **kwargs):
        saved_branch_rope = kwargs.pop(
            "branch_rope_settings", self.branch_rope_settings
        )
        nested_rope = _nested_rope(kwargs)
        given_branch_rope = _given_branch_rope(_branch_rope(kwargs))
        kwargs = normalize_nex_n3_config(kwargs)
        kwargs.setdefault("architectures", [_NEX_N3_ARCHITECTURE])
        # DeepseekV3Config defaults to one MTP layer; these checkpoints bundle none.
        kwargs.setdefault("num_nextn_predict_layers", 0)
        # Neither dense key given: DeepseekV3Config would default
        # first_k_dense_replace to 3 against the runtime's n_dense_layers.
        kwargs.setdefault("first_k_dense_replace", self.n_dense_layers)
        # DeepseekV3Config would copy qk_rope_head_dim into an absent head_dim.
        if kwargs.get("head_dim") is None:
            kwargs["head_dim"] = _RUNTIME_HEAD_DIM
        kwargs["model_type"] = "nex_n3"
        super().__init__(**kwargs)
        # DeepseekV3Config defaults to a grouped 8/4 pair the runtime never runs.
        if kwargs.get("topk_group") is None:
            self.topk_group = self.n_group
        _check_ungrouped_routing(n_group=self.n_group, topk_group=self.topk_group)
        if nested_rope:
            self.branch_rope_settings = _checkpoint_branch_rope(nested_rope)
        else:
            # A saved config is flat and carries the settings it was loaded with.
            self.branch_rope_settings = _merge_branch_rope(
                loaded=saved_branch_rope, override=given_branch_rope
            )
        _check_compress_attention_factor(
            settings=self.branch_rope_settings,
            factor=(self.rope_parameters or {}).get("factor", 1.0),
        )

    def to_dict(self):
        values = super().to_dict()
        values["model_type"] = "nex_n3"
        return values


def normalize_nex_n3_overrides(overrides: dict, *, config: NexN3Config) -> dict:
    if {"rope_scaling", "rope_parameters"} <= overrides.keys():
        # get_config would merge both into the one dict the checks see half of.
        raise ValueError(
            "Unsupported nex_n3 override: rope_scaling and rope_parameters name "
            "the same settings; give only one"
        )
    # A single-key override forms a pair with the other key's config value.
    if _EXPERT_GROUP_KEYS & overrides.keys():
        _check_ungrouped_routing(
            n_group=overrides.get("n_group", config.n_group),
            topk_group=overrides.get("topk_group", config.topk_group),
        )
    given = _given_branch_rope(_branch_rope(overrides))
    settings = _merge_branch_rope(loaded=config.branch_rope_settings, override=given)
    values = normalize_nex_n3_config(overrides)
    _sync_rope_type_aliases(values)
    _sync_main_rope_theta(values)
    _check_compress_attention_factor(
        settings=settings,
        factor=_effective_rope_factor(
            overrides=values, loaded=config.rope_parameters or {}
        ),
    )
    if given:
        # get_config sets the merge for its rotary check, later overrides and saves.
        values["branch_rope_settings"] = settings
    return values


def check_nex_n3_rotary(config: NexN3Config) -> None:
    # get_config calls this once the overrides are assigned,
    # so the factors are judged on the head dims the runtime reads.
    for key, value, supported in (
        ("qk_rope_head_dim", config.qk_rope_head_dim, _RUNTIME_ROPE_DIM),
        ("head_dim", config.head_dim, _RUNTIME_HEAD_DIM),
    ):
        if type(value) is not int or value != supported:
            raise ValueError(
                f"Unsupported nex_n3 config: {key}={value!r}; "
                f"the DeepSeek-V4 runtime only implements {supported}"
            )
    _check_rotary_factors(
        settings=config.branch_rope_settings,
        rope_dim=config.qk_rope_head_dim,
        head_dim=config.head_dim,
    )


def check_nex_n3_compress_rope_type(config: NexN3Config) -> None:
    # The compressed layers always run YaRN tables, which are plain RoPE at factor 1.
    rope = config.rope_parameters or {}
    factor = rope.get("factor", 1.0)
    for key in _ROPE_TYPE_ALIASES:
        rope_type = rope.get(key, "yarn")
        if rope_type == "yarn" or (rope_type == "default" and factor == 1):
            continue
        raise ValueError(
            f"Unsupported nex_n3 config: compressed rope_scaling {key}={rope_type!r} "
            f"with factor={factor!r}; the DeepSeek-V4 runtime only implements 'yarn'"
        )


def _configure_nex_n3_draft(model_config: Any) -> None:
    config = model_config.hf_config
    speculative_algorithm = model_config.speculative_algorithm
    # The DeepSeek-V4 NextN and DSpark draft layers run Sinkhorn hyper-connections.
    if config.hc_residual_mode == "identity":
        raise ValueError(
            "A NexN3 checkpoint with identity hyper-connections "
            "(hc_residual_mode=identity) cannot serve as a draft model; the "
            "DeepSeek-V4 draft layers implement Sinkhorn hyper-connections only. "
            "Provide a different draft model or disable speculative decoding."
        )
    from sglang.srt.speculative.dspark_components.dspark_config import (
        checkpoint_bundles_dspark_draft,
    )

    if checkpoint_bundles_dspark_draft(config) and speculative_algorithm in (
        None,
        "DSPARK",
    ):
        config.architectures[0] = "DeepseekV4ForCausalLMDSpark"
        return
    missing = (
        "a DSpark draft head"
        if speculative_algorithm == "DSPARK"
        else "NextN draft layers"
    )
    raise ValueError(
        f"This NexN3 checkpoint does not bundle {missing}. Provide an explicit "
        "compatible draft model or disable speculative decoding."
    )


register_draft_model_config(_NEX_N3_ARCHITECTURE, _configure_nex_n3_draft)
