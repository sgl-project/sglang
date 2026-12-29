"""Profile-driven F-side gather/reduce AFD cost mapping.

Layout and model dimensions are validated structurally from deployment config
and model_config rather than pinned to one model size or stage count.
"""

import copy

from ..native_config import NativeAFDConfig
from .cost_shapes import build_f_side_shapes
from .model_profiles import DeploymentLayout, resolve_model_profile

_REQUIRED_FIELDS = {
    "model",
    "mode",
    "ffn_ranks",
    "batch_size",
    "effective_kv",
    "layers",
    "native_config",
    "model_config",
}
_OPTIONAL_FIELDS = {"routing", "ffn_recipe", "gemm_recipe", "kv_cache_dtype"}


def _parse_f_side_native(config):
    if config["mode"] != "afd":
        raise ValueError("AFD_COST_MODE_UNSUPPORTED")
    ffn = config["ffn_ranks"]
    if type(ffn) is not int or ffn < 1:
        raise ValueError("AFD_COST_FFN_WIDTH_MISMATCH")
    native = config.get("native_config")
    if not isinstance(native, dict):
        raise ValueError("AFD_NATIVE_CONFIG_REQUIRED")
    selected = NativeAFDConfig.parse(native)
    if selected.routing != "f-side":
        raise ValueError("AFD_NATIVE_ROUTING_MISMATCH")
    if selected.ffn_ranks != ffn:
        raise ValueError("AFD_COST_FFN_WIDTH_MISMATCH")
    topology = DeploymentLayout(
        selected.attention_ranks,
        selected.stages,
        selected.ffn_ranks,
        config["batch_size"],
    )
    return selected, topology


def _resolve_f_side_context(config):
    if not _REQUIRED_FIELDS <= set(config) or (
        set(config) - _REQUIRED_FIELDS - _OPTIONAL_FIELDS
    ):
        raise ValueError(
            "AFD_PROFILE_CONFIG_UNSUPPORTED: use a matching execution adapter for other layouts/backends"
        )
    if "routing" in config and config["routing"] != "f-side":
        raise ValueError("AFD_NATIVE_ROUTING_MISMATCH")
    for name in ("ffn_recipe", "gemm_recipe"):
        if name in config and (not isinstance(config[name], str) or not config[name]):
            raise ValueError(f"AFD_PROFILE_CONFIG_UNSUPPORTED: invalid {name}")
    selected, topology = _parse_f_side_native(config)
    batch, kv = config["batch_size"], config["effective_kv"]
    world, ffn = topology.attention_ranks, topology.ffn_ranks
    if world < ffn or world % ffn != 0:
        raise ValueError("AFD_COST_WIDTH_UNSUPPORTED")
    if type(batch) is not int or batch <= 0 or batch % (world * topology.stages):
        raise ValueError("AFD_COST_BATCH_INVALID")
    if type(kv) is not int or kv <= 0:
        raise ValueError("AFD_COST_KV_INVALID")
    profile = resolve_model_profile(config)
    if (
        not profile.supports_f_side
        or type(config["layers"]) is not int
        or config["layers"] != profile.layers
        or profile.topk > profile.experts
        or profile.experts % ffn != 0
        or profile.vocab % world != 0
    ):
        raise ValueError("AFD_MODEL_PROFILE_UNSUPPORTED")
    if not profile.supports_attention_backend(selected.attention_backend):
        raise ValueError("AFD_SIMULATOR_ATTENTION_PROFILE_UNSUPPORTED")
    return profile, topology, selected.attention_backend


class FSideMapping:
    """Profile-driven F-side gather/reduce AFD cost mapping."""

    def __init__(self, config):
        self.config = copy.deepcopy(config)
        self.profile, self.layout, self.attention_backend = _resolve_f_side_context(
            self.config
        )
        self._shapes, self._optional_shapes = build_f_side_shapes(
            self.config,
            self.profile,
            self.layout,
            attention_backend=self.attention_backend,
        )

    def expected_shapes(self):
        return copy.deepcopy(self._shapes)

    def optional_shapes(self):
        return copy.deepcopy(self._optional_shapes)

    def event_call(self, event):
        kind, metadata = event["kind"], dict(event["metadata"])
        if kind in ("A2F", "F2A"):
            metadata["direction"], kind = kind, "p2p"
        if event["actor"].startswith(("A", "F")):
            metadata["role"] = event["actor"][0]
        return kind, metadata

    def resolve(self, kind, metadata):
        self._validate_call(kind, metadata)
        if kind == "attention_module":
            layer = metadata["layer"]
            attn_key = self.profile.attention_key(layer, self.attention_backend)
            keys = [
                "input_norm_first" if layer == 0 else "input_norm_residual",
                "qkv",
                "qk_norm_rope",
                attn_key,
                "o",
                "post_attention_norm",
            ]
        elif kind == "router_deepgemm_module":
            keys = ["router", "topk", "routed_experts_local_combine"]
        elif kind == "p2p":
            keys = ["p2p_" + metadata["direction"]]
        else:
            keys = [kind]
        if kind == "graph_replay_overhead" and metadata.get("role") != "F":
            meta_key = (
                "trt_metadata"
                if self.attention_backend == "trtllm_mha"
                else "attention_metadata"
            )
            keys.append(meta_key)
        return keys

    def _validate_call(self, kind, metadata):
        global_rows = self.layout.global_stage_rows
        if kind == "attention_module":
            if metadata["rows"] != self.layout.stage_rows:
                raise ValueError("AFD_COST_CALL_SHAPE_MISMATCH: attention_module")
            return
        if kind == "router_deepgemm_module":
            moe_shape = self._shapes["routed_experts_local_combine"]
            if (
                metadata["global_stage_tokens"] != global_rows
                or metadata["ep"] != self.layout.ffn_ranks
                or metadata["local_experts"] != moe_shape["local_experts"]
            ):
                raise ValueError("AFD_COST_CALL_SHAPE_MISMATCH: FFN module")
            if "recipe" in metadata and metadata["recipe"] != moe_shape["recipe"]:
                raise ValueError("AFD_COST_CALL_RECIPE_MISMATCH: FFN module")
            return
        key = "p2p_" + metadata["direction"] if kind == "p2p" else kind
        shape = self._shapes.get(key) or self._optional_shapes[key]
        if "rows" in metadata and metadata["rows"] != shape.get("rows", shape.get("m")):
            raise ValueError(f"AFD_COST_CALL_SHAPE_MISMATCH: {key} rows")
        for field in ("world", "ep", "local_experts", "k", "n"):
            if field in metadata and field in shape and metadata[field] != shape[field]:
                raise ValueError(f"AFD_COST_CALL_SHAPE_MISMATCH: {key} {field}")
        if "bytes" in metadata and metadata["bytes"] != shape["bytes_per_peer"]:
            raise ValueError("AFD_COST_CALL_SHAPE_MISMATCH: P2P bytes")
        if (
            "global_stage_tokens" in metadata
            and metadata["global_stage_tokens"] != global_rows
        ):
            raise ValueError("AFD_COST_CALL_SHAPE_MISMATCH: collective rows")
        if (
            "global_rows" in metadata
            and metadata["global_rows"] != self.layout.batch_size
        ):
            raise ValueError("AFD_COST_CALL_SHAPE_MISMATCH: global rows")
