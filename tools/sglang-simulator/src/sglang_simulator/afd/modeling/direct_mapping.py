"""Profile-driven Direct AFD cost mapping."""

import copy
import math

from ..native_config import NativeAFDConfig
from .cost_shapes import build_direct_shapes
from .model_profiles import DeploymentLayout, resolve_model_profile

_REQUIRED_FIELDS = {
    "model",
    "mode",
    "ffn_ranks",
    "batch_size",
    "effective_kv",
    "layers",
    "routing",
    "native_config",
    "model_config",
    "direct_group_alpha_ns",
    "direct_link_bandwidth_Bps",
    "direct_resource_policy",
}
_OPTIONAL_FIELDS = {
    "ffn_hardware",
    "ffn_recipe",
    "gemm_recipe",
    "kv_cache_dtype",
    "dense_placement",
}


class DirectMapping:
    """Profile-driven Direct AFD cost mapping across supported MoE model families."""

    def __init__(self, c):
        if (
            not _REQUIRED_FIELDS <= c.keys()
            or c.keys() - _REQUIRED_FIELDS - _OPTIONAL_FIELDS
        ):
            raise ValueError("DIRECT_PROFILE_CONFIG_UNSUPPORTED")
        if c["routing"] != "direct":
            raise ValueError("DIRECT_ROUTING_MISMATCH")
        if type(c["ffn_ranks"]) is not int or c["mode"] != "afd" or c["ffn_ranks"] < 1:
            raise ValueError("DIRECT_PROFILE_WIDTH")
        for name in ("direct_group_alpha_ns", "direct_link_bandwidth_Bps"):
            val = c[name]
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or val <= 0
            ):
                raise ValueError("DIRECT_PROFILE_PARAMETER_INVALID: " + name)
        if c["direct_resource_policy"] not in (
            "shared_endpoint_nic",
            "independent_links",
        ):
            raise ValueError("DIRECT_RESOURCE_POLICY_UNSUPPORTED")
        for name in {"ffn_hardware", "ffn_recipe", "gemm_recipe"} & c.keys():
            if not isinstance(c[name], str) or not c[name]:
                raise ValueError("DIRECT_PROFILE_PARAMETER_INVALID: " + name)
        dense_placement = c.get("dense_placement", "ffn")
        if dense_placement not in ("ffn", "attention"):
            raise ValueError("DIRECT_DENSE_PLACEMENT_UNSUPPORTED")
        native = c.get("native_config")
        if not isinstance(native, dict):
            raise ValueError("DIRECT_NATIVE_CONFIG_REQUIRED")
        selected = NativeAFDConfig.parse(native)
        if selected.routing != "direct":
            raise ValueError("DIRECT_ROUTING_MISMATCH")
        A, stages = selected.attention_ranks, selected.stages
        if selected.ffn_ranks != c["ffn_ranks"]:
            raise ValueError("DIRECT_NATIVE_LAYOUT_MISMATCH")

        self.dense_placement = dense_placement
        self.config = copy.deepcopy(c)
        self.layout = DeploymentLayout(A, stages, c["ffn_ranks"], c["batch_size"])
        self.profile = resolve_model_profile(c)
        self.attention_backend = selected.attention_backend
        if not self.profile.supports_attention_backend(self.attention_backend):
            raise ValueError("AFD_SIMULATOR_ATTENTION_PROFILE_UNSUPPORTED")
        if self.layout.stage_rows > selected.stage_capacity:
            raise ValueError("AFD_DIRECT_BUFFER_CAPACITY")

        p = self.profile
        if (
            any(type(v) is not int or v < 1 for v in p.core_dims())
            or c["layers"] != p.layers
            or p.topk > p.experts
            or p.experts % c["ffn_ranks"]
            or p.vocab % A
            or p.first_dense_layers > p.layers
            or p.num_hash_layers > p.layers
            or type(c["batch_size"]) is not int
            or c["batch_size"] < 1
            or c["batch_size"] % (A * stages)
            or type(c["effective_kv"]) is not int
            or c["effective_kv"] < 1
        ):
            raise ValueError("DIRECT_MODEL_OR_BATCH_MISMATCH")
        if p.first_dense_layers > 0:
            if p.intermediate_size < 1:
                raise ValueError("DIRECT_MODEL_OR_BATCH_MISMATCH")
            if dense_placement == "ffn" and (
                p.intermediate_size % c["ffn_ranks"] or A % c["ffn_ranks"]
            ):
                raise ValueError("DIRECT_DENSE_LAYOUT_UNSUPPORTED")

        self.rows = self.layout.stage_rows
        self.shapes, self._optional_shapes = build_direct_shapes(
            c,
            p,
            self.layout,
            attention_backend=self.attention_backend,
            dense_placement=dense_placement,
        )

    def expected_shapes(self):
        return copy.deepcopy(self.shapes)

    def optional_shapes(self):
        return copy.deepcopy(self._optional_shapes)

    def resolve(self, kind, metadata):
        if kind == "attention_module":
            if metadata["rows"] != self.rows:
                raise ValueError("DIRECT_ATTENTION_ROWS")
            layer = metadata["layer"]
            attn_key = self.profile.attention_key(layer, self.attention_backend)
            if not self.profile.uses_whole_attention_module:
                return [
                    "input_norm_first" if layer == 0 else "input_norm_residual",
                    "qkv",
                    "qk_norm_rope",
                    attn_key,
                    "o",
                    "post_attention_norm",
                ]
            if self.profile.has_outer_norms_in_attention:
                return ["input_norm", attn_key, "post_attention_norm"]
            return [attn_key]
        if kind == "graph_replay_overhead":
            if metadata.get("role") == "F":
                return ["ffn_step_submit"]
            meta_key = (
                "trt_metadata"
                if (
                    not self.profile.uses_whole_attention_module
                    and self.attention_backend == "trtllm_mha"
                )
                else "attention_metadata"
            )
            return [kind, meta_key]
        shape = self.shapes.get(kind) or self._optional_shapes.get(kind)
        if shape is None:
            raise ValueError("DIRECT_UNKNOWN_QUERY " + kind)
        if "rows" in metadata and metadata["rows"] != shape.get("rows", shape.get("m")):
            raise ValueError("DIRECT_ROWS_MISMATCH " + kind)
        for k in ("bytes", "world", "ep", "local_experts", "global_rows"):
            if k in metadata and k in shape and metadata[k] != shape[k]:
                raise ValueError("DIRECT_SHAPE_MISMATCH " + kind)
        return [kind]

    def event_call(self, event):
        meta = dict(event["metadata"])
        if event["actor"].startswith(("A", "F")):
            meta["role"] = event["actor"][0]
        return event["kind"], meta
