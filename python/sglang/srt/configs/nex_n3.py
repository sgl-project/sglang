"""Translate NexN3 checkpoint configs to the DeepSeek-V4 runtime's flat schema."""

from typing import Optional

from transformers import DeepseekV3Config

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
# The V4 flat rope_scaling keys; the runtime reads nothing else of the compress branch.
_FLAT_ROPE_KEYS = (
    "type",
    "rope_type",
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


def _check_main_rope(
    *, main: dict, values: dict, config: Optional["NexN3Config"] = None
) -> None:
    for key, value in main.items():
        if key == "rope_theta":
            continue
        if key == "partial_rotary_factor":
            # The runtime rotates qk_rope_head_dim channels of each head_dim head.
            rope_dim = values.get("qk_rope_head_dim")
            head_dim = values.get("head_dim")
            if config is not None:
                if rope_dim is None:
                    rope_dim = config.qk_rope_head_dim
                if head_dim is None:
                    head_dim = config.head_dim
            if rope_dim is None or head_dim is None:
                continue
            supported = rope_dim / head_dim
        elif key in _UNSCALED_MAIN_ROPE:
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


def _flatten_rope(values: dict, *, config: Optional["NexN3Config"] = None) -> None:
    rope = values.get("rope_scaling") or values.get("rope_parameters")
    if not isinstance(rope, dict) or not {"main", "compress"} & rope.keys():
        return
    main = rope.get("main") or {}
    _check_main_rope(main=main, values=values, config=config)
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


def _resolve_architectures(values: dict) -> None:
    # Some NexN3 checkpoints name the DeepSeek-V4 class, or no class at all.
    if "architectures" in values and values["architectures"] in _LEGACY_ARCHITECTURES:
        values["architectures"] = [_NEX_N3_ARCHITECTURE]


def normalize_nex_n3_config(
    values: dict, *, config: Optional["NexN3Config"] = None
) -> dict:
    values = dict(values)
    _check_supported_switches(values)
    _check_residual_mode(values)
    _resolve_architectures(values)
    _flatten_rope(values, config=config)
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

    def __init__(self, **kwargs):
        kwargs = normalize_nex_n3_config(kwargs)
        kwargs.setdefault("architectures", [_NEX_N3_ARCHITECTURE])
        # DeepseekV3Config defaults to one MTP layer; these checkpoints bundle none.
        kwargs.setdefault("num_nextn_predict_layers", 0)
        # Neither dense key given: DeepseekV3Config would default
        # first_k_dense_replace to 3 against the runtime's n_dense_layers.
        kwargs.setdefault("first_k_dense_replace", self.n_dense_layers)
        kwargs["model_type"] = "nex_n3"
        super().__init__(**kwargs)
        # DeepseekV3Config defaults to a grouped 8/4 pair the runtime never runs.
        if kwargs.get("topk_group") is None:
            self.topk_group = self.n_group
        _check_ungrouped_routing(n_group=self.n_group, topk_group=self.topk_group)

    def to_dict(self):
        values = super().to_dict()
        values["model_type"] = "nex_n3"
        return values


def normalize_nex_n3_overrides(overrides: dict, *, config: NexN3Config) -> dict:
    # A single-key override forms a pair with the other key's config value.
    if _EXPERT_GROUP_KEYS & overrides.keys():
        _check_ungrouped_routing(
            n_group=overrides.get("n_group", config.n_group),
            topk_group=overrides.get("topk_group", config.topk_group),
        )
    return normalize_nex_n3_config(overrides, config=config)


def nex_n3_draft_architecture(
    config: NexN3Config, *, speculative_algorithm: Optional[str]
) -> str:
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
        return "DeepseekV4ForCausalLMDSpark"
    missing = (
        "a DSpark draft head"
        if speculative_algorithm == "DSPARK"
        else "NextN draft layers"
    )
    raise ValueError(
        f"This NexN3 checkpoint does not bundle {missing}. Provide an explicit "
        "compatible draft model or disable speculative decoding."
    )
